    if(shared_ranks && n<=1024 && !blockIdx.x){
        extern __shared__ unsigned short shared_ids[];
        auto groups=shared_ids,index=groups+1024,widths=index+1024;
        __shared__ int ng;
        int tid=threadIdx.x;
        component_ids(r,n,groups,index,widths,ng);
        component_ranks(r,n,groups,index,widths,ng);
        __syncthreads();
        using Scan=cub::BlockScan<int,T>;__shared__ typename Scan::TempStorage scan;
        int total=0;
        for(int base=0;base<ng;base+=T){
            int g=base+tid,offset,sum;
            Scan(scan).ExclusiveSum(g<ng?r.widths[g]:0,offset,sum);
            if(g<ng)r.col_begin[g]=total+offset;
            total+=sum;__syncthreads();
        }
        if(!tid)w.s->groups=ng;
    }else if((!shared_ranks || n>1024) && !t){
        int ng=0,cols=0; size_t inv=0;
        for(int j=0;j<n;++j)if(r.group[j]==j)r.parent[j]=ng++;
        for(int j=0;j<n;++j){int g=r.parent[r.group[j]];r.group[j]=g;r.index[j]=r.widths[g]++;}
        for(int g=0;g<ng;++g){r.col_begin[g]=cols;cols+=r.widths[g];r.inverse_begin[g]=int(min(inv,Rows::words));inv+=size_t(r.widths[g])*r.widths[g];}
        w.s->groups=ng;
    }
    grid.sync();

    scatter_component_rows<Groups>(r,n,m,w.s->groups,[](int,int){});
}
