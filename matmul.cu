#include <iostream>
#include <fstream>
#include <vector>
#include <chrono>
#include <iomanip>
#include <string>
#include <cmath>
#include <cuda_runtime.h>
using namespace std;
using namespace std::chrono;

bool readMatrix(const string& fn, vector<vector<double>>& M, int& n){
    ifstream fin(fn); if(!fin.is_open()){cerr<<"no file "<<fn<<endl;return false;}
    fin>>n; M.assign(n,vector<double>(n));
    for(int i=0;i<n;i++)for(int j=0;j<n;j++)fin>>M[i][j];
    fin.close(); return true;
}
void writeMatrix(const string& fn,const vector<vector<double>>& M,int n){
    ofstream f(fn); f<<n<<"\n"<<fixed<<setprecision(6);
    for(int i=0;i<n;i++){for(int j=0;j<n;j++){f<<M[i][j];if(j<n-1)f<<" ";}f<<"\n";}
    f.close();
}
void mulCPU(const vector<vector<double>>&A,const vector<vector<double>>&B,
            vector<vector<double>>&C,int n){
    C.assign(n,vector<double>(n,0.0));
    for(int i=0;i<n;i++)for(int k=0;k<n;k++){double a=A[i][k];
        for(int j=0;j<n;j++)C[i][j]+=a*B[k][j];}
}
__global__ void mulKernel(const double*A,const double*B,double*C,int n){
    int r=blockIdx.y*blockDim.y+threadIdx.y;
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(r<n&&c<n){double s=0;for(int k=0;k<n;k++)s+=A[r*n+k]*B[k*n+c];C[r*n+c]=s;}
}
void mulCUDA(const vector<vector<double>>&A,const vector<vector<double>>&B,
             vector<vector<double>>&C,int n,int bx,int by){
    size_t sz=n*n*sizeof(double); double *dA,*dB,*dC;
    cudaMalloc(&dA,sz);cudaMalloc(&dB,sz);cudaMalloc(&dC,sz);
    for(int i=0;i<n;i++)
        cudaMemcpy(dA+i*n, A[i].data(), n*sizeof(double), cudaMemcpyHostToDevice);
    for(int i=0;i<n;i++)
        cudaMemcpy(dB+i*n, B[i].data(), n*sizeof(double), cudaMemcpyHostToDevice);
    dim3 block(bx,by),grid((n+bx-1)/bx,(n+by-1)/by);
    cudaEvent_t s,e;cudaEventCreate(&s);cudaEventCreate(&e);
    cudaEventRecord(s); mulKernel<<<grid,block>>>(dA,dB,dC,n);
    cudaEventRecord(e); cudaEventSynchronize(e);
    float ms=0; cudaEventElapsedTime(&ms,s,e);
    for(int i=0;i<n;i++)
        cudaMemcpy(C[i].data(), dC+i*n, n*sizeof(double), cudaMemcpyDeviceToHost);
    cudaFree(dA);cudaFree(dB);cudaFree(dC);
    cudaEventDestroy(s);cudaEventDestroy(e);
    cout<<"  [CUDA] Время ядра: "<<fixed<<setprecision(6)<<ms/1000.0
        <<" сек (block "<<bx<<"x"<<by<<")"<<endl;
}
int main(int argc,char**argv){
    string fA="matrix_a.txt",fB="matrix_b.txt",fO="result_cuda.txt";
    if(argc>=4){fA=argv[1];fB=argv[2];fO=argv[3];}
    vector<vector<double>>A,B,C; int nA,nB;
    if(!readMatrix(fA,A,nA))return 1; if(!readMatrix(fB,B,nB))return 1;
    if(nA!=nB){cerr<<"size mismatch "<<nA<<" vs "<<nB<<endl;return 1;}
    int n=nA; cout<<"Размер: "<<n<<" x "<<n<<endl;
    auto t0=high_resolution_clock::now(); mulCPU(A,B,C,n);
    auto t1=high_resolution_clock::now();
    double cpu=duration_cast<microseconds>(t1-t0).count()/1e6;
    cout<<"\nБлок 8x8\n";   mulCUDA(A,B,C,n,8,8);
    cout<<"\nБлок 16x16\n"; mulCUDA(A,B,C,n,16,16);
    cout<<"\nБлок 32x32\n"; mulCUDA(A,B,C,n,32,32);
    writeMatrix(fO,C,n);
    long long ops=2LL*n*n*n;
    cout<<"\nCPU: "<<cpu<<" сек, "<<setprecision(2)<<ops/1e9/cpu<<" GFLOPS\n";
    return 0;
}
