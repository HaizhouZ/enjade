__device__ __forceinline__ void shared_block_add(const Assembly&s,int element,int a,int b,
 const float*f,int local,float*result){
 if(element<s.membrane_elements){
  if(f[19*192+local]==0)return;
  float m0=f[6*192+local]*((a==1)-(a==0))+f[8*192+local]*((a==2)-(a==0));
  float m1=f[7*192+local]*((a==1)-(a==0))+f[15*192+local]*((a==2)-(a==0));
  float n0=f[6*192+local]*((b==1)-(b==0))+f[8*192+local]*((b==2)-(b==0));
  float n1=f[7*192+local]*((b==1)-(b==0))+f[15*192+local]*((b==2)-(b==0));
  float dp=m0*n0+m1*n1;
  float nc=m0*(f[27*192+local]*n0+f[28*192+local]*n1)+m1*(f[28*192+local]*n0+f[29*192+local]*n1);
  float cc=f[31*192+local]*(m1*n0-m0*n1),diagonal=f[30*192+local]*dp;
  float f0[3],f1[3],ga[3],gb[3],normal[3],fa[3],fb[3];
  #pragma unroll
  for(int i=0;i<3;i++){
   f0[i]=f[i*192+local];f1[i]=f[(3+i)*192+local];normal[i]=f[(24+i)*192+local];
   ga[i]=m0*f[(9+i)*192+local]+m1*f[(12+i)*192+local];
   gb[i]=n0*f[(9+i)*192+local]+n1*f[(12+i)*192+local];
   fa[i]=m0*f0[i]+m1*f1[i];fb[i]=n0*f0[i]+n1*f1[i];
  }
  float damping=f[18*192+local];
  #pragma unroll
  for(int i=0;i<3;i++)for(int j=0;j<3;j++){
   float v=f[16*192+local]*ga[i]*gb[j]+diagonal*(i==j)-normal[i]*normal[j]*nc;
   v+=cc*((j==(i+2)%3)*normal[(i+1)%3]-(j==(i+1)%3)*normal[(i+2)%3]);
   v+=damping*(dp*(f0[i]*f0[j]+f1[i]*f1[j])+fb[i]*fa[j]);
   result[i*3+j]+=v*f[17*192+local];
  }
 }else{
  #pragma unroll
  for(int i=0;i<3;i++)for(int j=0;j<3;j++)result[i*3+j]+=f[12*192+local]*f[(a*3+i)*192+local]*f[(b*3+j)*192+local];
 }
}
