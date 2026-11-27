#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cuda/atomic>
#include <cub/block/block_scan.cuh>
#include <climits>
#include <cmath>
#include <algorithm>
#include <type_traits>
constexpr int T=128,Groups=16,DIRECTIONS=3;
#ifndef VERTEX_SPATIAL_ROWS
#define VERTEX_SPATIAL_ROWS
#endif
constexpr int Width=T;
#include "../simplex_core.cuh"
struct LP{int m,n;const int* owner;const double *a,*b,*u,*cost; const int *live_rows;
    __device__ bool resolve(){if(!live_rows)return true;int count=*live_rows;
        if(count<0 || count>m)return false;m=count;return true;}
};
struct Status{int n,m,groups,steps,paired,failed,maxwidth,maxsteps;};
struct Rows{
    static constexpr size_t words=INT_MAX;
    
    int *parent,*widths,*counts,*group,*index,*col_begin,*inverse_begin,*columns,*row_begin,*offsets,*order,*count,*cols,*raw,*ids,*map,*basis,*slot,*orig,*active;
    double *rhs,*value,*x,*prices,*inv,*table,*vec;
    int pitch;
    __host__ __device__ Rows(LP q,int *p,double *v){
        int n=q.n,m=q.m; pitch=m;
        parent=p;widths=parent+n;counts=widths+n;group=counts+n;index=group+n;
        col_begin=index+n;inverse_begin=col_begin+n;columns=inverse_begin+n;row_begin=columns+n;
        offsets=row_begin+n;order=offsets+64*n;count=order+m;cols=count+m;raw=cols+14*m;
        ids=raw+m;map=ids+n;basis=map+n;slot=basis+n;orig=slot+n;active=orig+n;
        rhs=v;value=rhs+m;x=value+14*m;prices=x+n;table=prices+n;vec=table+3*(m+2*n);inv=vec+4*n;
    }
};
struct Scratch {int *i;double *v,*out;Status *s;};
__device__ int col(LP q,int r,int k){return q.owner[2*r+k/7]+k%7;}
#include "presolve.cuh"
template<bool Columns> __device__ void compact(LP q,Scratch w,cooperative_groups::grid_group grid){
    Rows r(q,w.i,w.v);int t=threadIdx.x,total=0,size=Columns?q.n:q.m;
    int first=size*blockIdx.x/gridDim.x,last=size*(blockIdx.x+1)/gridDim.x;
    int *temporary=Columns?r.index:r.order,*offset=r.active+q.m+2*q.n;
    using Scan=cub::BlockScan<int,T>;__shared__ typename Scan::TempStorage temp;
    for(int tile=first;tile<last;tile+=T){
        int j=tile+t;bool keep=false;
        if(Columns){keep=j<last && r.parent[j];}
        else if(j<last && r.count[j]){
            for(int k=0;k<14;k++)if(q.a[k*q.m+j] && r.map[col(q,j,k)]>=0){keep=true;break;}
        }
        int loc,sum;Scan(temp).ExclusiveSum(int(keep),loc,sum);
        if(j<last)temporary[j]=keep?total+loc:-1;
        total+=sum;__syncthreads();
    }
    if(!t)offset[blockIdx.x]=total;grid.sync();
    if(!blockIdx.x && !t){int acc=0;for(int i=0;i<Groups;i++){int v=offset[i];offset[i]=acc;acc+=v;}
        if(Columns)w.s->n=acc;else w.s->m=acc;
    }
    grid.sync();
    for(int j=first+t;j<last;j+=T){int id=temporary[j];if(id>=0)id+=offset[blockIdx.x];
        if(Columns){r.map[j]=id;if(id>=0)r.ids[id]=j;w.out[j]=id<0 && q.cost[j]>0?q.u[j]:0.;}
        else if(id>=0)r.raw[id]=j;
    }
    grid.sync();
}
__global__ void partition(LP q,Scratch w,bool shared_ranks){
    if(!q.resolve()){if(!threadIdx.x)atomicOr(&w.s->failed,8);return;}
    auto grid=cooperative_groups::this_grid();int t=blockIdx.x*T+threadIdx.x,stride=T*gridDim.x;
    compact<true>(q,w,grid);compact<false>(q,w,grid);
    int n=w.s->n,m=w.s->m;if(!n)return;
    Rows r(q,w.i,w.v);
    
    for(int j=t;j<n;j+=stride){r.parent[j]=j;r.widths[j]=0;}
    grid.sync();
    for(int i=t;i<m;i+=stride){
        int raw=r.raw[i],cnt=0,leader=-1;
        for(int k=0;k<14;k++){
            double a=q.a[k*q.m+raw];if(!a)continue;int j=col(q,raw,k),v=r.map[j];
            if(v<0)continue;
            if(!cnt++)r.cols[i]=v;
            if(leader<0){leader=v;continue;}
            leader=join_component(r.parent,leader,v);
        }

    }
    grid.sync();for(int j=t;j<n;j+=stride)r.group[j]=group_root(r.parent,j);grid.sync();
#include "scheduler.cuh"
__global__ void pack(LP q,Scratch w){
    if(!q.resolve()){if(!threadIdx.x)atomicOr(&w.s->failed,8);return;}
    Rows r(q,w.i,w.v);
    for(int pos=blockIdx.x*T+threadIdx.x;pos<w.s->m;pos+=gridDim.x*T){
        int raw=r.raw[r.order[pos]],cnt=0;double b=q.b[raw];
        for(int k=0;k<14;k++){
            double a=q.a[k*q.m+raw];if(!a)continue;
            int j=col(q,raw,k),v=r.map[j];if(v<0){b=fma(-a,w.out[j],b);continue;}
            if(!cnt)r.order[pos]=v;int at=cnt++*r.pitch+pos;r.cols[at]=r.index[v];r.value[at]=a;
        }
        r.count[pos]=cnt;r.rhs[pos]=b;
    }
}
constexpr int RowBlocks=8;
struct ScanMailbox {
    int scanning,group,log_blocks,live;unsigned arrivals,epoch;
    int oldcols,newcols,sharedcols,rank,pivot[DIRECTIONS],direction[DIRECTIONS];double ray[DIRECTIONS],point[DIRECTIONS];int face[DIRECTIONS];
    Candidate best[2*RowBlocks],axis[RowBlocks*DIRECTIONS];
};
__device__ ScanMailbox* mailbox(Rows &r,LP q){
    size_t at=reinterpret_cast<size_t>(r.active+q.m+2*q.n+Groups);
    return reinterpret_cast<ScanMailbox*>((at+7)&~size_t(7));
}
// Only these resident blocks participate. Other blocks progress independent LPs.
__device__ void scan_barrier(ScanMailbox *box){
    __syncthreads();
    if(!threadIdx.x){
        cuda::atomic_ref<unsigned,cuda::thread_scope_device> arrivals(box->arrivals),epoch(box->epoch);
        unsigned turn=arrivals.fetch_add(1,cuda::memory_order_acq_rel);
        int shift=box->log_blocks;unsigned mask=(1u<<shift)-1;
        if((turn&mask)==mask)epoch.store((turn>>shift)+1,cuda::memory_order_release);
        else while(epoch.load(cuda::memory_order_acquire)==(turn>>shift)){}
    }
    __syncthreads();
}
__global__ void crash(LP q,Scratch w){
    if(!q.resolve()){if(!threadIdx.x)atomicOr(&w.s->failed,8);return;}
    auto grid=cooperative_groups::this_grid();int t=blockIdx.x*T+threadIdx.x,stride=gridDim.x*T;
    Rows r(q,w.i,w.v);int n=w.s->n;
    if(!t){
        auto box=mailbox(r,q);int largest=4*T-1;box->group=-1;box->epoch=box->arrivals=0;
        for(int g=0;g<w.s->groups;g++)if(r.counts[g]>largest){largest=r.counts[g];box->group=g;}
        box->log_blocks=min(3,31-__clz(unsigned(largest/T)));
    }
    for(int j=t;j<n;j+=stride)r.index[j]=q.cost[r.ids[r.columns[j]]]>0;
    grid.sync();
    for(;;){
        if(!t)w.s->maxsteps=0;
        for(int j=t;j<n;j+=stride)r.slot[j]=r.index[j];
        grid.sync();bool changed=false;
        for(int i=t;i<w.s->m;i+=stride){
            int cb=r.col_begin[r.group[r.order[i]]];double excess=-r.rhs[i];unsigned pos=0;
            for(int k=0;k<r.count[i];k++){
                int at=k*r.pitch+i,j=cb+r.cols[at];if(!r.slot[j])continue;
                double z=r.value[at];excess=__fma_ru(z,q.u[r.ids[r.columns[j]]],excess);
                if(z>0)pos|=1u<<k;
            }
            if(excess>0)for(;pos;pos&=pos-1)changed|=atomicExch(r.index+cb+r.cols[(__ffs(pos)-1)*r.pitch+i],0)!=0;
        }
        if(__syncthreads_or(changed) && !threadIdx.x)atomicExch(&w.s->maxsteps,1);
        grid.sync();int repeat=w.s->maxsteps;grid.sync();if(!repeat)break;
    }
}

template<bool Distributed>
__device__ void scan_rows(LP q, Rows &r, int n, int m, int cb, int rb,
                          const double *xs,const double *p0,const double *p1,const int *active,
                          double *basic,double *dir,double *second,Candidate *nominees,
                          Candidate &leave,Candidate &other){
    int d=m+2*n,t=threadIdx.x;
    int blocks=Distributed?1<<mailbox(r,q)->log_blocks:1;
    auto variable=[&](int j){return r.ids[r.columns[cb+j]];};
    Candidate axis[2]={{1e300,INT_MAX,-1},{1e300,INT_MAX,-1}};
    for(int i=(Distributed?blockIdx.x*T:0)+t;i<d;i+=T*blocks){
        double a=0.,b=0.,s=0.;
        if(!active[i]){
            if(i<m){
                int row=rb+i;s=r.rhs[row];
                for(int k=0;k<r.count[row];k++){
                    int at=k*r.pitch+row,j=r.cols[at];double z=r.value[at];
                    s=fma(-z,xs[j],s);a=fma(z,p0[j],a);b=fma(z,p1[j],b);
                }
            }else{
                int j=(i-m)%n;bool upper=i>=m+n;
                s=upper?q.u[variable(j)]-xs[j]:xs[j];a=upper?p0[j]:-p0[j];b=upper?p1[j]:-p1[j];
            }
        }
        dir[i]=a;second[i]=b;basic[i]=s;
        if(a>1e-12)axis[0]=choose<true>(axis[0],{fmax(0.,s)/a,i,i});
        if(b>1e-12)axis[1]=choose<true>(axis[1],{fmax(0.,s)/b,i,i});
    }
    leave=group_best<true>(axis[0],nominees);__syncthreads();
    other=group_best<true>(axis[1],nominees);__syncthreads();

    if constexpr(Distributed){
        ScanMailbox *box=mailbox(r,q);
        if(!t){box->best[2*blockIdx.x]=leave;box->best[2*blockIdx.x+1]=other;}
        scan_barrier(box);
        if(!blockIdx.x){
            for(int k=1;k<blocks;k++){
                leave=choose<true>(leave,box->best[2*k]);other=choose<true>(other,box->best[2*k+1]);
            }
        }
    }
}
template<int W> __device__ __forceinline__ void project_width(LP q,Rows &r,int n,int m,int cb,int rb,const double *xs,
        const double *vectors,const int *active,double *basic,double *slopes,int stride){
    constexpr int k=W;
    Candidate limiting[DIRECTIONS];__shared__ Candidate reduce[T/32];
    for(int a=0;a<k;a++)limiting[a]={1e300,INT_MAX,-1};
    extern __shared__ double memory[]; double *tile=memory+4096;
    const bool fits=n<=160;
    if(fits){
        for(int j=threadIdx.x;j<n;j+=T){tile[j]=xs[j];for(int a=0;a<k;a++)tile[(a+1)*160+j]=vectors[a*n+j];}
        __syncthreads();
    }
    auto column=[&](int a,int j){return fits?tile[(a+1)*160+j]:vectors[a*n+j];};
    int *live=reinterpret_cast<int*>(slopes+DIRECTIONS*(stride+q.n));
    int blocks=1<<mailbox(r,q)->log_blocks;
    for(int i=blockIdx.x*T+threadIdx.x;i<m+2*n;i+=T*blocks){
        double slack=0.,v[DIRECTIONS]={};
        if(!active[i]){
            if(i<m){int row=rb+i;slack=r.rhs[row];
                for(int h=0;h<r.count[row];h++){int at=h*r.pitch+row,j=r.cols[at];double c=r.value[at];
                    slack=fma(-c,fits?tile[j]:xs[j],slack);for(int a=0;a<k;a++)v[a]=fma(c,column(a,j),v[a]);}
            }else{int j=(i-m)%n;bool upper=i>=m+n;
                slack=upper?q.u[r.ids[r.columns[cb+j]]]-xs[j]:xs[j];
                for(int a=0;a<k;a++)v[a]=(upper?1.:-1.)*vectors[a*n+j];}
        }
        bool limits=false;for(int a=0;a<k;a++)limits|=v[a]>0.;
        unsigned mask=__activemask(),set=__ballot_sync(mask,limits);
        if(limits){
            int lane=threadIdx.x%32,lead=__ffs(set)-1,at=0;
            if(lane==lead)at=atomicAdd(&mailbox(r,q)->live,__popc(set));
            at=__shfl_sync(set,at,lead);
            live[at+__popc(set & ((1u<<lane)-1))]=i;
        }
        basic[i]=slack;for(int a=0;a<k;a++){
            slopes[a*stride+i]=v[a];
            if(v[a]>1e-12)limiting[a]=choose<true>(limiting[a],{fmax(0.,slack)/v[a],i,i});
        }
    }
    for(int a=0;a<k;a++){
        Candidate h=group_best<true>(limiting[a],reduce);__syncthreads();
        if(!threadIdx.x)mailbox(r,q)->axis[blockIdx.x*DIRECTIONS+a]=h;
    }
}
__device__ void project_rows(LP q,Rows &r,int n,int m,int cb,int rb,const double *xs,
        const double *vectors,const int *active,double *basic,double *slopes,int stride,int k){
#define PROJECT(W) project_width<W>(q,r,n,m,cb,rb,xs,vectors,active,basic,slopes,stride)
    if(k==1)PROJECT(1);else if(k==2)PROJECT(2);else if(k==3){if constexpr(DIRECTIONS>=3)PROJECT(3);}
    else if constexpr(DIRECTIONS==4)PROJECT(4);
#undef PROJECT
}
// All team members evaluate disjoint rows of the same ratio test.
template<int k> __device__ Candidate team_ratio(ScanMailbox *box,int d,int stride,
                int *live,double *basic,double *slopes,Candidate *nominees){
    Candidate hit={1e300,INT_MAX,-1};
    int count=box->live,blocks=1<<box->log_blocks;
    double ray[k],point[k];int face[k];
    for(int a=0;a<k;a++){ray[a]=box->ray[a];point[a]=box->point[a];face[a]=box->face[a];}
    for(int at=blockIdx.x*T+threadIdx.x;at<count+k;at+=blocks*T){
        const int i=at<count?live[at]:d+at-count;
        bool active=false;for(int a=0;a<k;a++)active|=i==face[a];
        if(active)continue;
        double den=0.,slack=i<d?basic[i]:0.;
        for(int a=0;a<k;a++){
            double v=i<d?slopes[a*stride+i]:-double(i-d==a);
            den=fma(v,ray[a],den);slack=fma(-v,point[a],slack);
        }
        if(den>1e-12)hit=choose<true>(hit,{fmax(0.,slack)/den,i,i});
    }
    hit=group_best<true>(hit,nominees);__syncthreads();
    if(!threadIdx.x)box->best[blockIdx.x]=hit;
    scan_barrier(box);
    if(!blockIdx.x)for(int b=1;b<blocks;b++)hit=choose<true>(hit,box->best[b]);
    return hit;
}
template<bool Owner>
__device__ void write_inverse(ScanMailbox *box,Rows &r,int n,int cb,int budget,const double *vectors,const double *correction,
                double *resident,int shared,int prev,int used,int rank,const int *release,const int *map){
    extern __shared__ double memory[];
    double *vec=Owner?memory+4096:memory;
    double *corr=Owner?memory+2*n:vec+DIRECTIONS*n;
    const int t=threadIdx.x;
    for(int j=t;j<n;j+=T){
        double sign=r.index[cb+j]?-1.:1.;
        for(int a=0;a<rank;a++){vec[a*n+j]=sign*vectors[map[a]*n+j];corr[a*n+j]=correction[a*n+j];}
    }
    __syncthreads();
    int team=1<<box->log_blocks;
    int start=Owner?0:shared+(blockIdx.x-1)*(T/32);
    int end=Owner?min(shared,used):used;
    int jump=Owner?T/32:(team-1)*(T/32);
    for(int col=start+t/32;col<end;col+=jump){
        int idx=r.orig[cb+col],lane=t%32;
        double *dest=Owner?resident+col*n:r.inv+size_t(cb)*budget+(col-shared)*n;
        double v[DIRECTIONS];bool changed=false;
        for(int a=0;a<rank;a++){v[a]=vec[a*n+idx];changed|=v[a]!=0.;}
        if(!changed && col<prev){for(int a=lane;a<rank;a+=32)dest[release[a]]=0.;continue;}
        for(int j=lane;j<n;j+=32){
            double old=col<prev?dest[j]:double(idx==j);
            for(int a=0;a<rank;a++)if(j==release[a])old=0.;
            for(int a=0;a<rank;a++)old=fma(-v[a],corr[a*n+j],old);
            dest[j]=old;
        }
    }
}
template<bool Team> __device__ void solve_groups(LP q,Scratch w,int budget,int first,int interval,int assisted,int *unfinished){
    Rows r(q,w.i,w.v);int t=threadIdx.x;
    __shared__ Candidate nominees[T/32];
    extern __shared__ double memory[];
    constexpr int entries=4096;
    for(int g=first;g<w.s->groups;g+=interval){
        int n=r.widths[g],m=r.counts[g],cb=r.col_begin[g],rb=r.row_begin[g];
        if(!Team && g==assisted)continue;
        auto ids=r.columns+cb;
        auto variable=[&](int j){return r.ids[ids[j]];};
        int d=m+2*n,off=rb+2*cb,stride=q.m+2*q.n;
        bool local=6*n<entries;
        double *xs=local?memory:r.x+cb,*price=local?xs+n:r.prices+cb;
        double *p0=local?price+n:r.vec+4*cb,*p1=p0+n,*v0=p1+n,*v1=v0+n;
        int remaining=local?entries-6*n:entries;
        bool cache_rows=!Team && 3*d<=remaining/2;
        double *arena=local?memory+6*n:memory;
        double *basic=cache_rows?arena:r.table+off,*dir=cache_rows?basic+d:basic+stride,*second=cache_rows?dir+d:dir+stride;
        if(cache_rows){remaining-=3*d;arena+=3*d;}

        double *gx=r.x+cb,*gp=r.vec+4*cb,*gq=gp+n;
        ScanMailbox *box=mailbox(r,q);
        if constexpr(Team){
            if(blockIdx.x){
                for(;;){
                    scan_barrier(box);int scanning=box->scanning;
                    if(!scanning){scan_barrier(box);break;}
                    double *vectors=r.inv+size_t(q.n)*(budget+2);
                    if(scanning==-9){
                        double *correction=vectors+DIRECTIONS*(q.n+stride);
                        write_inverse<false>(box,r,n,cb,budget,vectors,correction,nullptr,box->sharedcols,box->oldcols,box->newcols,box->rank,box->pivot,box->direction);
                        scan_barrier(box);continue;
                    }
                    if(scanning<0){
                        double *slopes=vectors+DIRECTIONS*q.n;
                        int *live=reinterpret_cast<int*>(slopes+DIRECTIONS*(stride+q.n));
                        switch(-scanning){
                            case 1:team_ratio<1>(box,d,stride,live,basic,slopes,nominees);break;
                            case 2:team_ratio<2>(box,d,stride,live,basic,slopes,nominees);break;
                            case 3:team_ratio<3>(box,d,stride,live,basic,slopes,nominees);break;
                            
                        }
                        continue;
                    }
                    project_rows(q,r,n,m,cb,rb,gx,vectors,r.active+off,basic,vectors+DIRECTIONS*q.n,stride,scanning);
                    scan_barrier(box);
                }
                continue;
            }
        }
        SubsetInverse sub{n,min(remaining/n,budget),r.slot+cb,r.orig+cb,nullptr,arena,r.inv+size_t(cb)*budget};
        int *basis=r.basis+cb,*active=r.active+off;
        int *flip=r.index+cb;
        bool cache_meta=remaining>=2*n && n<=256;
        if(cache_meta){
            // Take the descriptor arrays from the resident inverse arena.
            int *meta=reinterpret_cast<int*>(arena);
            basis=meta;sub.slot=meta+n;sub.original=meta+2*n;flip=meta+3*n;
            int take=2*n;
            if(!Team && remaining-take>=(d+1)/2){active=meta+4*n;take+=(d+1)/2;}
            sub.resident=arena+take;sub.shared_columns=min((remaining-take)/n,budget);
            for(int j=t;j<n;j+=T)flip[j]=r.index[cb+j];
        }
        __syncthreads();
        auto sign=[&](int i){return flip[i]?-1.:1.;};
        for(int j=t;j<n;j+=T){
            bool up=flip[j];xs[j]=up?q.u[variable(j)]:0.;
            price[j]=sign(j)*q.cost[variable(j)];basis[j]=m+j+int(up)*n;sub.slot[j]=-1;
        }
        __syncthreads();
        for(int i=t;i<d;i+=T)active[i]=i<m?0:(i==basis[(i-m)%n]);
        __syncthreads();
        int used=0,steps=0,pairs=0;
        bool optimal=false;
        auto derivative=[&](int i,int j){
            if(i>=m){int a=(i-m)%n;return (i<m+n?-1.:1.)*sign(a)*sub.read(j,a);}
            int h=rb+i;double v=0.;for(int k=0;k<r.count[h];k++){
                int p=k*r.pitch+h;v=fma(r.value[p]*sign(r.cols[p]),sub.read(j,r.cols[p]),v);
            }
            return v;
        };
        if constexpr(Team){
#include "subspace.cuh"
        }else while(steps<budget){
            Candidate pick={0.,INT_MAX,-1},alt=pick;
            for(int side=0;side<2;side++){
                Candidate c={0.,INT_MAX,-1};
                for(int j=t;j<n;j+=T)if(price[j]>1e-10 && j!=pick.id){
                    double scale=basis[j]>=m?q.u[variable((basis[j]-m)%n)]:1.;
                    c=choose<false>(c,{price[j]*scale,j,j});
                }
                c=group_best<false>(c,nominees);__syncthreads();if(side)alt=c;else pick=c;
            }
            if(pick.id==INT_MAX){optimal=true;break;}
            pick.value=price[pick.id];if(alt.id!=INT_MAX)alt.value=price[alt.id];
            int l=pick.id,h=alt.id;bool two=h!=INT_MAX && budget-steps>=2 && d<=46340;
            for(int j=t;j<n;j+=T){p0[j]=sign(j)*sub.read(l,j);p1[j]=two?sign(j)*sub.read(h,j):0.;}
            __syncthreads();
            if constexpr(Team){
                if(!t)box->scanning=1;
                if(local)for(int j=t;j<n;j+=T){gx[j]=xs[j];gp[j]=p0[j];gq[j]=p1[j];}
                scan_barrier(box);
            }
            Candidate leave,other;
            scan_rows<Team>(q,r,n,m,cb,rb,xs,p0,p1,active,basic,dir,second,nominees,leave,other);
            if(leave.id==INT_MAX){if(!t)atomicOr(&w.s->failed,1);break;}
            int f=leave.id,z=-1;double xstep=leave.value,ystep=0.;
            if(two && other.id!=INT_MAX){
                PivotStep step=select_exchange(d,dir,second,basic,pick,alt,leave,other,nominees);
                if(step.first>=0){
                    int i=step.first,j=step.second;
                    double det=dir[i]*second[j]-dir[j]*second[i];
                    double x=(basic[i]*second[j]-basic[j]*second[i])/det,y=(dir[i]*basic[j]-dir[j]*basic[i])/det;
                    bool bad=!(x>0 && y>0);
                    for(int a=t;a<d;a+=T)bad|=dir[a]*x+second[a]*y-basic[a]>2e-12;
                    if(!__syncthreads_or(bad)){f=i;z=j;xstep=x;ystep=y;}
                }
                if(z<0 && step.prefer_alternate){l=h;f=other.id;xstep=other.value;for(int j=t;j<n;j+=T)p0[j]=p1[j];}
            }
            __syncthreads();
            if(steps+1+(z>=0)==budget){
                for(int j=t;j<n;j+=T)xs[j]=fma(p0[j],xstep,fma(p1[j],ystep,xs[j]));
                steps=budget;pairs+=z>=0;__syncthreads();break;
            }
            for(int j=t;j<n;j+=T){
                xs[j]=fma(p0[j],xstep,fma(p1[j],ystep,xs[j]));
                v0[j]=derivative(f,j);v1[j]=z>=0?derivative(z,j):0.;
            }
            __syncthreads();
            // D=-B^{-1}. Replacing active rows uses one or two pivot rows of A*D.
            double a=v0[l],b=z>=0?v0[h]:0.,c=z>=0?v1[l]:0.,e=z>=0?v1[h]:1.;
            double det=a*e-b*c;
            double gl=price[l],gh=z>=0?price[h]:0.;
            __syncthreads();
            for(int j=t;j<n;j+=T){
                double u=v0[j],v=v1[j];
                if(j==l){u=1.;v=0.;}if(z>=0 && j==h){u=0.;v=1.;}
                double a0=(e*u-b*v)/det,a1=(a*v-c*u)/det;
                double old=(j==l || (z>=0 && j==h))?0.:price[j];
                price[j]=fma(-gl,a0,fma(-gh,a1,old));v0[j]=a0;v1[j]=a1;
            }
            __syncthreads();
            int prev=used;
            bool add0=sub.slot[l]<0,add1=z>=0 && sub.slot[h]<0;__syncthreads();
            if(!t){
                if(add0){sub.slot[l]=used;sub.original[used]=l;}
                if(add1){sub.slot[h]=used+add0;sub.original[used+add0]=h;}
                active[basis[l]]=0;basis[l]=f;active[f]=1;
                if(z>=0){active[basis[h]]=0;basis[h]=z;active[z]=1;}
            }
            used+=int(add0)+int(add1);__syncthreads();
            exchange_columns(sub,n,used,n,
                [&](int k){
                    int i=sub.original[k];double first=sign(i)*p0[i],second=z>=0?sign(i)*p1[i]:0.;
                    int slot=k<prev && first==0. && second==0.?-1:k;
                    return InverseColumn{slot,i,k>=prev,first,second};
                },
                [](int j){return j;},
                [&](int j,InverseColumn col,double old){
                    if(j==l || (z>=0 && j==h))old=0.;
                    return inverse_rank_two(old,col.first,col.second,v0[j],v1[j]);
                });
            __syncthreads();steps+=1+(z>=0);pairs+=z>=0;
        }
        if constexpr(Team){
            if(!t)box->scanning=0;scan_barrier(box);scan_barrier(box);
        }
        for(int j=t;j<n;j+=T){
            int v=variable(j);w.out[v]=xs[j];
            if(unfinished)unfinished[v]=!optimal;
        }
        if(!t){atomicAdd(&w.s->steps,steps);atomicAdd(&w.s->paired,pairs);atomicMax(&w.s->maxsteps,steps);atomicMax(&w.s->maxwidth,n);}
        __syncthreads();
    }
}
__global__ void solve(LP q,Scratch w,int budget,bool assist,int *unfinished){
    if(!q.resolve()){if(!threadIdx.x)atomicOr(&w.s->failed,8);return;}
    Rows r(q,w.i,w.v);int assisted=assist?mailbox(r,q)->group:-1;
    int team=1<<mailbox(r,q)->log_blocks;
    if(assisted>=0 && blockIdx.x<team){
        solve_groups<true>(q,w,budget,assisted,w.s->groups,assisted,unfinished);
    }else{
        int reserved=assisted>=0?team:0;
        solve_groups<false>(q,w,budget,blockIdx.x-reserved,gridDim.x-reserved,assisted,unfinished);
    }
}
__global__ void publish(LP q,Scratch w){
    if(!q.resolve()){if(!threadIdx.x)atomicOr(&w.s->failed,8);return;}
    for(int j=blockIdx.x*T+threadIdx.x;j<q.n;j+=T*gridDim.x){
        double x=w.out[j];if(!(x>=-1e-9 && x<=q.u[j]+1e-9))atomicOr(&w.s->failed,2);
        w.out[j]=float(fmin(q.u[j],fmax(0.,x)));
    }
}
__global__ void certify(LP q,Scratch w){
    if(!q.resolve()){if(!threadIdx.x)atomicOr(&w.s->failed,8);return;}
    for(int i=blockIdx.x*T+threadIdx.x;i<q.m;i+=T*gridDim.x){
        double x=-q.b[i];for(int k=0;k<14;k++){double a=q.a[k*q.m+i];if(a)x=__fma_ru(a,w.out[col(q,i,k)],x);}
        if(!(x<=8e-7))atomicOr(&w.s->failed,4);
    }
}
extern "C" size_t integers(int n,int m){return 84ull*n+18ull*m+Groups+(sizeof(ScanMailbox)+7)/4;}
extern "C" size_t doubles(int n,int m,int budget){return (18ull+DIRECTIONS)*m+(14ull+budget+4*DIRECTIONS)*n+(m+2ull*n+1)/2;}
// A cooperative scan group must fit on the device together with the owner.
// Query capacity once per host thread/device, outside the replayed graph.
struct GridLimits {int device=-1,closure_blocks,crash_blocks,solve_blocks;bool shared_ranks;};
template<class Kernel> static cudaError_t capacity(Kernel kernel,int shared_bytes,int sms,int &blocks){
    int per_sm=0;
    auto error=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm,kernel,T,shared_bytes);
    if(error==cudaSuccess)blocks=std::min(48,sms*per_sm);
    return error;
}
static cudaError_t configure(GridLimits &limits){
    int device,sms,partition_blocks;
    auto error=cudaGetDevice(&device);
    if(error!=cudaSuccess || device==limits.device)return error;
    if((error=cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,device))!=cudaSuccess)return error;
    if((error=capacity(closure,0,sms,limits.closure_blocks))!=cudaSuccess ||
       (error=capacity(crash,0,sms,limits.crash_blocks))!=cudaSuccess ||
       (error=capacity(solve,(32768+8*(DIRECTIONS+1)*160),sms,limits.solve_blocks))!=cudaSuccess ||
       (error=capacity(partition,12288,sms,partition_blocks))!=cudaSuccess)return error;
    limits.shared_ranks=partition_blocks>=Groups;limits.device=device;
    return cudaSuccess;
}
extern "C" int resident_primal_solve_pending(LP q,Scratch w,int budget,int *unfinished,cudaStream_t stream){
    if(budget<=0 || q.n<=0 || q.m<0)return -1;
    static thread_local GridLimits limits;
    auto error=configure(limits);if(error!=cudaSuccess)return error;
    if(unfinished){
        error=cudaMemsetAsync(unfinished,0,sizeof(int)*q.n,stream);
        if(error!=cudaSuccess)return error;
    }
    cudaMemsetAsync(w.s,0,sizeof(Status),stream);cudaMemsetAsync(w.i,0,sizeof(int)*q.n,stream);
    LP raw=q;Rows layout(q,w.i,w.v);double *one=layout.inv+size_t(q.n)*budget,*two=one+q.n;
    cudaMemcpyAsync(one,raw.u,sizeof(double)*q.n,cudaMemcpyDeviceToDevice,stream);
    bounds<<<96,T,0,stream>>>(q,raw.u,one);
    cudaMemcpyAsync(two,one,sizeof(double)*q.n,cudaMemcpyDeviceToDevice,stream);
    bounds<<<96,T,0,stream>>>(q,one,two);q.u=two;
    void *closure_args[]={&q,&w};
    auto ce=cudaLaunchCooperativeKernel((void*)closure,limits.closure_blocks,T,closure_args,0,stream);if(ce!=cudaSuccess)return ce;
    
    bool shared_ranks=limits.shared_ranks;void *args[]={&q,&w,&shared_ranks};
    auto err=cudaLaunchCooperativeKernel((void*)partition,Groups,T,args,shared_ranks?12288:0,stream);if(err!=cudaSuccess)return err;
    pack<<<96,T,0,stream>>>(q,w);
    ce=cudaLaunchCooperativeKernel((void*)crash,limits.crash_blocks,T,closure_args,0,stream);if(ce!=cudaSuccess)return ce;

    bool assist=limits.solve_blocks>RowBlocks;
    if(assist){
        void *team_args[]={&q,&w,&budget,&assist,&unfinished};
        ce=cudaLaunchCooperativeKernel((void*)solve,limits.solve_blocks,T,team_args,(32768+8*(DIRECTIONS+1)*160),stream);
        if(ce!=cudaSuccess)return ce;
    }else solve<<<96,T,(32768+8*(DIRECTIONS+1)*160),stream>>>(q,w,budget,false,unfinished);
    publish<<<40,T,0,stream>>>(raw,w);certify<<<96,T,0,stream>>>(raw,w);
    return cudaGetLastError();
}

extern "C" int resident_primal_solve(LP q,Scratch w,int budget,cudaStream_t stream){
    return resident_primal_solve_pending(q,w,budget,nullptr,stream);
}
