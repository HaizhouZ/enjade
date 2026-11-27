// Reduce a current dictionary to k improving coordinates and materialize
// the same projected inequalities for every coordinate in one row traversal.
constexpr int K=DIRECTIONS;
double *vectors=r.inv+size_t(q.n)*(budget+2);
double *slopes=vectors+K*q.n;
double *correction=slopes+size_t(K)*stride;
int iters=0;
while(steps<budget){
    int axis[K],k=0;
    for(;k<K && k+steps<budget;k++){
        Candidate best={0.,INT_MAX,-1};
        for(int j=t;j<n;j+=T){
            bool eligible=price[j]>1e-10;
            for(int a=0;a<k;a++)eligible &= j!=axis[a];
            if(eligible){
                double cap=basis[j]>=m?q.u[variable((basis[j]-m)%n)]:1.;
                best=choose<false>(best,{price[j]*cap,j,j});
            }
        }
        best=group_best<false>(best,nominees);__syncthreads();
        if(best.id==INT_MAX)break;
        axis[k]=best.id;
        for(int j=t;j<n;j+=T)vectors[k*n+j]=sign(j)*sub.read(axis[k],j);
        __syncthreads();
    }
    if(!k){optimal=true;break;}
    iters++;
    if(!t){box->scanning=k;box->live=0;}
    for(int j=t;j<n;j+=T)gx[j]=xs[j];
    scan_barrier(box);
    project_rows(q,r,n,m,cb,rb,gx,vectors,active,basic,slopes,stride,k);
    scan_barrier(box);

    
    int face[K],rank=0,release[K],block[K],map[K],loc[K];double step[K]={},inverse[K][K]={};
    auto vertex=[&](auto width){
    constexpr int k=decltype(width)::value;
    // With nonnegative step coordinates, a row with no positive projected
    // coefficient cannot block any feasible step from this anchor.
    int count=box->live;int *live=reinterpret_cast<int*>(correction+K*q.n);
    // Each face is either a packed inequality or a coordinate lower bound.
    auto coeff=[&](int face,int a){return face<d?slopes[a*stride+face]:-double(face-d==a);};
    
    double aux[K][K];
    auto factor=[&](){
        if constexpr(k==1){
            double den=coeff(face[0],0);if(fabs(den)<=1e-12)return false;
            inverse[0][0]=1./den;return true;
        }
        if constexpr(k==2){
            double a=coeff(face[0],0),b=coeff(face[0],1),c=coeff(face[1],0),e=coeff(face[1],1);
            double determinant=a*e-c*b,scale=fmax(fabs(a),fabs(c));
            if(scale<=1e-12 || fabs(determinant)<=1e-12*scale)return false;
            double invdet=1./determinant;
            inverse[0][0]=e*invdet;inverse[0][1]=-b*invdet;
            inverse[1][0]=-c*invdet;inverse[1][1]=a*invdet;return true;
        }
        if constexpr(k==3){
            // Fixed-size cofactor inverse. Keep pivoted elimination below for
            // poorly scaled or nearly dependent rows.
            double a=coeff(face[0],0),b=coeff(face[0],1),c=coeff(face[0],2);
            double d0=coeff(face[1],0),e=coeff(face[1],1),f=coeff(face[1],2);
            double g=coeff(face[2],0),h=coeff(face[2],1),i=coeff(face[2],2);
            double A=e*i-f*h,B=c*h-b*i,C=b*f-c*e;
            double D=f*g-d0*i,E=a*i-c*g,F=c*d0-a*f;
            double G=d0*h-e*g,H=b*g-a*h,I=a*e-b*d0;
            double det=fma(a,A,fma(b,D,c*G));
            double norm=fmax(fabs(a)+fabs(b)+fabs(c),fmax(fabs(d0)+fabs(e)+fabs(f),fabs(g)+fabs(h)+fabs(i)));
            double adj=fmax(fabs(A)+fabs(B)+fabs(C),fmax(fabs(D)+fabs(E)+fabs(F),fabs(G)+fabs(H)+fabs(I)));
            if(fabs(det)>1e-10*fmax(1.,norm)*adj){
                double v=1./det;
                inverse[0][0]=A*v;inverse[0][1]=B*v;inverse[0][2]=C*v;
                inverse[1][0]=D*v;inverse[1][1]=E*v;inverse[1][2]=F*v;
                inverse[2][0]=G*v;inverse[2][1]=H*v;inverse[2][2]=I*v;return true;
            }
            if(face[0]==face[1] || face[0]==face[2] || face[1]==face[2])return false;
        }

        for(int a=0;a<k;a++)for(int b=0;b<k;b++){
            aux[a][b]=coeff(face[a],b);inverse[a][b]=double(a==b);
        }
        for(int a=0;a<k;a++){
            int lead=a;for(int b=a+1;b<k;b++)if(fabs(aux[b][a])>fabs(aux[lead][a]))lead=b;
            if(fabs(aux[lead][a])<=1e-12)return false;
            for(int j=0;j<k;j++){
                double tmp=aux[a][j];aux[a][j]=aux[lead][j];aux[lead][j]=tmp;
                tmp=inverse[a][j];inverse[a][j]=inverse[lead][j];inverse[lead][j]=tmp;
            }
            double den=aux[a][a];
            for(int j=0;j<k;j++){aux[a][j]/=den;inverse[a][j]/=den;}
            for(int b=0;b<k;b++)if(b!=a){
                double u=aux[b][a];for(int j=0;j<k;j++){
                    aux[b][j]=fma(-u,aux[a][j],aux[b][j]);inverse[b][j]=fma(-u,inverse[a][j],inverse[b][j]);
                }
            }
        }
        return true;
    };
    // Try all k axis blockers together, as in the original planar certificate.
    bool certified=true;
    int axis_face[K];
    Candidate best_axis={-1.,INT_MAX,-1};double axis_step[K];
    for(int a=0;a<k;a++){
        Candidate hit={1e300,INT_MAX,-1};
        for(int b=0;b<(1<<box->log_blocks);b++)hit=choose<true>(hit,box->axis[b*K+a]);
        face[a]=axis_face[a]=hit.id;
        if(hit.id==INT_MAX)certified=false;
        else best_axis=choose<false>(best_axis,{hit.value*price[axis[a]],a,hit.id});
        axis_step[a]=hit.value;
    }
    bool valid=true;
    certified=certified && factor();
    if(certified){
        for(int a=0;a<k;a++){
            double mult=0.;for(int b=0;b<k;b++){
                step[a]+=inverse[a][b]*basic[face[b]];mult+=inverse[b][a]*price[axis[b]];
            }
            certified &= step[a]>1e-12 && mult>=0.;
        }
        if(certified){
            bool bad=false;for(int at=t;at<count;at+=T){int i=live[at];double err=-basic[i];for(int a=0;a<k;a++)err=fma(step[a],coeff(i,a),err);bad|=err>2e-13;}
            certified=!__syncthreads_or(bad);
        }
    }
    if(!certified){
        for(int a=0;a<k;a++){step[a]=0.;face[a]=d+a;}
        // First axis blocking intersection was already found by projection.
        // Initialize the dictionary there, skipping the origin-to-axis ratio scan.
        if(axis_face[0]==INT_MAX){if(!t)atomicOr(&w.s->failed,16);return;}
        face[0]=axis_face[0];step[0]=axis_step[0];
        // Feasible simplex edge walk in the selected subspace. Bland order
        // uses stable face IDs for both releasing and blocking constraints.
        for(;;){
            if(!factor()){valid=false;break;}
            int release=-1;
            for(int a=0;a<k;a++){
                double gain=0.;for(int b=0;b<k;b++)gain-=price[axis[b]]*inverse[b][a];
                if(gain>1e-10 && (release<0 || face[a]<face[release]))release=a;
            }
            if(release<0)break;
            double ray[k];for(int b=0;b<k;b++)ray[b]=-inverse[b][release];
            if(!t){box->scanning=-k;for(int a=0;a<k;a++){box->ray[a]=ray[a];box->point[a]=step[a];box->face[a]=face[a];}}
            scan_barrier(box);
            Candidate hit=team_ratio<k>(box,d,stride,live,basic,slopes,nominees);
            if(hit.id==INT_MAX){valid=false;break;}
            for(int b=0;b<k;b++)step[b]-=hit.value*inverse[b][release];
            face[release]=hit.id;
        }
    }
    // The planar rule already prefers a single axis unless the vertex
    // strictly improves its gain. Apply the same tie policy in k dimensions.
    double vertex_gain=0.;for(int a=0;a<k;a++)vertex_gain+=step[a]*price[axis[a]];
    if(!valid || !(vertex_gain>best_axis.value+1e-12)){
        if(best_axis.id==INT_MAX){if(!t)atomicOr(&w.s->failed,16);return;}
        for(int a=0;a<k;a++){face[a]=d+a;step[a]=0.;}
        int a=best_axis.id;face[a]=best_axis.owner;step[a]=axis_step[a];
        inverse[a][a]=1./coeff(face[a],a);
    }
    int nr=0;
    for(int a=0;a<k;a++){
        if(face[a]<d){block[nr]=face[a];loc[nr++]=a;}
        bool lower=false;for(int b=0;b<k;b++)lower|=face[b]==d+a;
        if(!lower){map[rank]=a;release[rank++]=axis[a];}
    }
    if(rank==0){if(!t)atomicOr(&w.s->failed,16);return;}
    };
    if(k==1)vertex(std::integral_constant<int,1>{});
    else if(k==2)vertex(std::integral_constant<int,2>{});
    else if(k==3){if constexpr(K>=3)vertex(std::integral_constant<int,3>{});}
    else if constexpr(K==4)vertex(std::integral_constant<int,4>{});
    if(!rank)break;
    for(int j=t;j<n;j+=T)for(int a=0;a<k;a++)xs[j]=fma(step[a],vectors[a*n+j],xs[j]);
    __syncthreads();
    steps+=rank;pairs+=rank==2;
    if(steps>=budget){break;}
    double gain[K];for(int a=0;a<rank;a++)gain[a]=price[release[a]];
    __syncthreads();
    for(int j=t;j<n;j+=T){
        int unit=-1;for(int a=0;a<rank;a++)if(j==release[a])unit=a;
        double rhs[K];for(int a=0;a<rank;a++)rhs[a]=unit<0?derivative(block[a],j):double(a==unit);
        double pc=unit<0?price[j]:0.;
        for(int a=0;a<rank;a++){
            double v=0.;for(int b=0;b<rank;b++)v=fma(inverse[map[a]][loc[b]],rhs[b],v);
            correction[a*n+j]=v;pc=fma(-gain[a],v,pc);
        }
        price[j]=pc;
    }
    __syncthreads();int prev=used;
    for(int a=0;a<rank;a++){
        int j=release[a];bool fresh=sub.slot[j]<0;__syncthreads();
        if(!t){if(fresh){sub.slot[j]=used;sub.original[used]=j;r.orig[cb+used]=j;}
            active[basis[j]]=0;basis[j]=block[a];active[block[a]]=1;}
        used+=fresh;__syncthreads();
    }
    if(n<=160 && box->log_blocks>0){
        bool overflow=used>sub.shared_columns;
        if(overflow){
            if(!t){box->scanning=-9;box->oldcols=prev;box->newcols=used;box->sharedcols=sub.shared_columns;box->rank=rank;
                for(int a=0;a<rank;a++){box->pivot[a]=release[a];box->direction[a]=map[a];}}
            scan_barrier(box);
        }
        write_inverse<true>(box,r,n,cb,budget,vectors,correction,sub.resident,sub.shared_columns,prev,used,rank,release,map);
        if(overflow)scan_barrier(box);
    }else
    for(int pos=t;pos<n*used;pos+=T){
        int j=pos%n,s=pos/n,idx=sub.original[s];
        double old=s<prev?sub.stored(j,s):double(idx==j);
        for(int a=0;a<rank;a++)if(j==release[a])old=0.;
        for(int a=0;a<rank;a++)old=fma(-sign(idx)*vectors[map[a]*n+idx],correction[a*n+j],old);
        sub.stored(j,s)=old;
    }
    __syncthreads();
}
if(!t)r.inverse_begin[g]=iters;
