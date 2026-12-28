#include <cuda_runtime.h>
#include <cublas_v2.h>
#include "patches.h"
#include <cmath>
constexpr int D=1152,H=16,A=72,T=128;
__device__ float val(B x){return __bfloat162float(x);}
__device__ B bf(float x){return __float2bfloat16(x);}
__device__ int row(int i,int w){return i/4/(w/2)*2+(i/2)%2;}
__device__ int col(int i,int w){return i/4%(w/2)*2+i%2;}
__global__ void position(B* x,const B* p,int h,int w){
 int i=blockIdx.x;
 float y=row(i,w)*47.f/(h-1),z=col(i,w)*47.f/(w-1);
 int r=int(y),c=int(z),u=min(47,r+1),v=min(47,c+1);
 y-=r;z-=c;
 for(int j=threadIdx.x;j<D;j+=blockDim.x){
  float a=(1-z)*val(p[(r*48+c)*D+j])+z*val(p[(r*48+v)*D+j]);
  float b=(1-z)*val(p[(u*48+c)*D+j])+z*val(p[(u*48+v)*D+j]);
  x[i*D+j]=bf(val(x[i*D+j])+val(bf((1-y)*a+y*b)));
 }
}
__global__ void rotate(B* qkv,int w){
 int i=blockIdx.x;
 for(int j=threadIdx.x;j<D;j+=blockDim.x){
  int k=j%36,off=i*3*D+j/36*72+k;
  float a=(k<18?row(i,w):col(i,w))*powf(10000.f,-float(k%18)/18);
  float c=cosf(a),s=sinf(a);
  float x=val(qkv[off]),y=val(qkv[off+36]);
  qkv[off]=bf(x*c-y*s);qkv[off+36]=bf(y*c+x*s);
 }
}
// One 256-thread block per row. The final barrier protects shared reuse.
template<bool MAX=false> __device__ float reduce(float x){
 __shared__ float scratch[256];int t=threadIdx.x;
 scratch[t]=x;__syncthreads();
 for(int k=128;k;k/=2){if(t<k)scratch[t]=MAX?fmaxf(scratch[t],scratch[t+k]):scratch[t]+scratch[t+k];__syncthreads();}
 x=scratch[0];__syncthreads();return x;
}
__global__ void norm(const B* x,B* out,const B* gamma,const B* beta){
 int i=blockIdx.x*D;float s=0;
 for(int j=threadIdx.x;j<D;j+=256)s+=val(x[i+j]);
 float mean=reduce(s)/D;s=0;
 for(int j=threadIdx.x;j<D;j+=256){float f=val(x[i+j])-mean;s+=f*f;}
 float inv=rsqrtf(reduce(s)/D+1e-6f);
 for(int j=threadIdx.x;j<D;j+=256)out[i+j]=bf((val(x[i+j])-mean)*inv*val(gamma[j])+val(beta[j]));
}
__global__ void softmax(B* p,int n){
 p+=blockIdx.x*n;float m=-INFINITY;
 for(int i=threadIdx.x;i<n;i+=256)m=fmaxf(m,val(p[i]));
 m=reduce<true>(m);float s=0;
 for(int i=threadIdx.x;i<n;i+=256)s+=expf(val(p[i])-m);
 s=reduce(s);
 for(int i=threadIdx.x;i<n;i+=256)p[i]=bf(expf(val(p[i])-m)/s);
}
__global__ void finish(B* y,const B* bias,B* skip,int count,int width,int gelu){
 int i=blockIdx.x*256+threadIdx.x;if(i>=count)return;
 float x=val(bf(val(y[i])+val(bias[i%width])));
 if(gelu==1)x=.5f*x*(1+tanhf(.7978845608f*(x+.044715f*x*x*x)));
 if(gelu==2)x=.5f*x*(1+erff(x*.7071067812f));
 if(skip)skip[i]=bf(val(skip[i])+x);else y[i]=bf(x);
}
struct Blas {
 cublasHandle_t handle;
 Blas(){check(cublasCreate(&handle)==CUBLAS_STATUS_SUCCESS,"cublas init");}
 ~Blas(){cublasDestroy(handle);}
 // Column-major view of row-major matrices. Strides are elements, not bytes.
 void mm(bool trans,int m,int n,int k,B* a,int lda,B* b,int ldb,B* c,int ldc,
         int batch=1,int sa=0,int sb=0,int sc=0,float alpha=1){
  float zero=0;
  auto rc=cublasGemmStridedBatchedEx(handle,trans?CUBLAS_OP_T:CUBLAS_OP_N,CUBLAS_OP_N,
   m,n,k,&alpha,a,CUDA_R_16BF,lda,sa,b,CUDA_R_16BF,ldb,sb,&zero,c,CUDA_R_16BF,ldc,sc,
   batch,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT);
  check(rc==CUBLAS_STATUS_SUCCESS,"GEMM failed: "+std::to_string(rc));
 }
};
struct Encoder {
 Weights& weights;Blas blas;
 int n;Buffer x,tmp,wide,att,scores;
 Encoder(Weights& weights,int n):weights(weights),n(n),x(n*D),tmp(n*1536),wide(n*4304),att(n*D),scores(H*T*n){}
 void linear(string key,B* in,B* out,int rows,int k,int m,int gelu=0,B* skip=nullptr){
  blas.mm(true,m,rows,k,weights[key+".weight"],k,in,k,out,m);
  finish<<<(rows*m+255)/256,256>>>(out,weights[key+".bias"],skip,rows*m,m,gelu);
  cu(cudaGetLastError());
 }
 void ln(string key){norm<<<n,256>>>(x.p,tmp.p,weights[key+".weight"],weights[key+".bias"]);}
 void encode(const Image& img){
  cu(cudaMemcpy(tmp.p,img.patches.data(),n*1536*sizeof(B),cudaMemcpyHostToDevice));
  linear("patch_embed.proj",tmp.p,x.p,n,1536,D);
  position<<<n,256>>>(x.p,weights["pos_embed.weight"],img.h,img.w);
  for(int i=0;i<27;i++){
   string k="blocks."+std::to_string(i)+".";
   ln(k+"norm1");linear(k+"attn.qkv",tmp.p,wide.p,n,D,3*D);
   rotate<<<n,256>>>(wide.p,img.w);
   for(int start=0;start<n;start+=T){
    int t=std::min(T,n-start);
    blas.mm(true,n,t,A,wide.p+D,3*D,wide.p+start*3*D,3*D,scores.p,n,H,A,A,t*n,1.f/std::sqrt(float(A)));
    softmax<<<H*t,256>>>(scores.p,n);
    blas.mm(false,A,t,n,wide.p+2*D,3*D,scores.p,n,att.p+start*D,D,H,A,t*n,A);
   }
   linear(k+"attn.proj",att.p,tmp.p,n,D,D,0,x.p);
   ln(k+"norm2");linear(k+"mlp.linear_fc1",tmp.p,wide.p,n,D,4304,1);
   linear(k+"mlp.linear_fc2",wide.p,tmp.p,n,4304,D,0,x.p);
  }
  cu(cudaDeviceSynchronize());
 }
 B* merge(){
  ln("merger.norm");
  linear("merger.linear_fc1",tmp.p,wide.p,n/4,4*D,4*D,2);
  linear("merger.linear_fc2",wide.p,att.p,n/4,4*D,2048);
  cu(cudaDeviceSynchronize());return att.p;
 }
};
#ifdef QWE_VISION_SERVER
#include "bridge.h"
#include <sstream>
namespace qwengine::vision {
void encode(const std::string& dir,const std::string& rgb,void* dst){
 std::istringstream input(rgb);Image img(input);int n=img.h*img.w;
 Weights weights(dir);Encoder model(weights,n);model.encode(img);
 cu(cudaMemcpy(dst,model.merge(),size_t(n/4)*2048*sizeof(B),cudaMemcpyDeviceToDevice));
}
__global__ void scatter(float* X,const B* features){
 int row=blockIdx.x;
 for(int j=threadIdx.x;j<2048;j+=256){
  float value=val(features[row*2048+j]);
  for(int s=0;s<4;s++)X[(row*4+s)*2048+j]=value;
 }
}
void inject(float* X,void* features,int rows,cudaStream_t stream){
 scatter<<<rows,256,0,stream>>>(X,static_cast<B*>(features));cu(cudaGetLastError());
}
}
#else
void dump(const char* path,B* arr,size_t count){
 std::vector<B> host(count);cu(cudaMemcpy(host.data(),arr,count*2,cudaMemcpyDeviceToHost));
 for(auto b:host)check(std::isfinite(__bfloat162float(b)),"nonfinite result");
 std::ofstream out(path,std::ios::binary);out.write((char*)host.data(),count*2);out.close();check(bool(out),"write failed");
}
int main(int argc,char** argv)try{
 check(argc==4||argc==5,"vision_probe MODEL_DIR RGB_FILE OUT_BF16 [HIDDEN_BF16]");
 Image img(argv[2]);int n=img.h*img.w;
 size_t free,total,after;cu(cudaMemGetInfo(&free,&total));
 check(free>1700ULL*1048576,"insufficient VRAM reserve");
 Weights weights(argv[1]);Encoder model(weights,n);model.encode(img);
 auto result=model.merge();cu(cudaMemGetInfo(&after,&total));
 dump(argv[3],result,n/4*2048);if(argc==5)dump(argv[4],model.x.p,n*D);
 std::cout<<"grid="<<img.h<<"x"<<img.w<<" output="<<n/4<<"x2048 tensors="<<weights.data.size()<<" weights="<<weights.bytes<<" delta_MiB="<<(double(free)-after)/1048576<<" free_MiB="<<after/1048576<<'\n';
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
#endif
