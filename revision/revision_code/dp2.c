// Exact finite-horizon DP for the two-warehouse SCIM benchmark (phi fixed).
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#define L (-80)
int main(int argc, char** argv){
  if(argc < 17){fprintf(stderr,"args\n");return 1;}
  int T=atoi(argv[1]); double D=atof(argv[2]); int Pp=atoi(argv[3]);
  int Xmax=atoi(argv[4]), FC=atoi(argv[5]), CW=atoi(argv[6]), VC=atoi(argv[7]);
  double cp=atof(argv[8]), cv=atof(argv[9]), cf=atof(argv[10]), hf=atof(argv[11]), hw=atof(argv[12]), cb=atof(argv[13]);
  int nn=atoi(argv[14]); // noise support size
  double* pn = malloc(sizeof(double)*nn);
  char* tok = strtok(argv[15], ","); for(int k=0;k<nn;k++){pn[k]=atof(tok); tok=strtok(NULL,",");}
  const char* outpath = argv[16];
  int NI = CW - L + 1, NF = FC + 1;
  size_t NS = (size_t)NF*NI*NI;
  double *V = calloc(NS, sizeof(double)), *Vn = calloc(NS, sizeof(double)), *W = calloc(NS, sizeof(double));
  unsigned char* pol = malloc((size_t)T*NS*3);
  #define IDX(f,a,b) (((size_t)(f)*NI + (size_t)((a)-L))*NI + (size_t)((b)-L))
  for(int t=T-1;t>=0;t--){
    int base = (int)floor(D*(1.0+sin(2.0*M_PI*(double)t/(double)Pp)));
    // W(F', y1, y2)
    for(int f=0; f<NF; f++) for(int y1=L; y1<=CW; y1++) for(int y2=L; y2<=CW; y2++){
      double acc = hf*f;
      for(int a=0;a<nn;a++){ if(pn[a]==0) continue; int d1=base+a; int n1=y1-d1; double c1 = n1>0? hw*n1 : cb*(-n1); if(n1<L) n1=L;
        for(int b=0;b<nn;b++){ if(pn[b]==0) continue; int d2=base+b; int n2=y2-d2; double c2 = n2>0? hw*n2: cb*(-n2); if(n2<L) n2=L;
          acc += pn[a]*pn[b]*(c1+c2+Vn[IDX(f,n1,n2)]); } }
      W[IDX(f,y1,y2)] = acc;
    }
    for(int f=0; f<NF; f++) for(int i1=L; i1<=CW; i1++) for(int i2=L; i2<=CW; i2++){
      int h1 = CW - i1; if(h1<0) h1=0; if(h1>CW) h1=CW;
      int h2 = CW - i2; if(h2<0) h2=0; if(h2>CW) h2=CW;
      double best=1e300; int bx=0,bz1=0,bz2=0;
      for(int x=0;x<=Xmax;x++){ int A = f+x; if(A>FC) A=FC;
        for(int z1=0; z1<=h1 && z1<=A; z1++){ double lc1 = cv*z1 + cf*((z1+VC-1)/VC);
          for(int z2=0; z2<=h2 && z1+z2<=A; z2++){
            double v = cp*x + lc1 + cv*z2 + cf*((z2+VC-1)/VC) + W[IDX(A-z1-z2, i1+z1, i2+z2)];
            if(v < best - 1e-12){best=v;bx=x;bz1=z1;bz2=z2;} } } }
      V[IDX(f,i1,i2)] = best;
      size_t o = ((size_t)t*NS + IDX(f,i1,i2))*3; pol[o]=bx; pol[o+1]=bz1; pol[o+2]=bz2;
    }
    double* tmp=Vn; Vn=V; V=tmp;
    fprintf(stderr,"t=%d done V(0,0,0)=%.4f\n", t, Vn[IDX(0,0,0)]);
  }
  printf("%.6f\n", Vn[IDX(0,0,0)]);
  FILE* fo=fopen(outpath,"wb"); fwrite(pol,1,(size_t)T*NS*3,fo); fclose(fo);
  return 0;
}
