#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <time.h>
#include <omp.h>

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static double median(double *v, int n) {
    for (int i=0;i<n;i++) for(int j=i+1;j<n;j++) if(v[j]<v[i]) {
        double z=v[i];v[i]=v[j];v[j]=z;
    }
    return v[n/2];
}

int main(void) {
    const size_t n=(size_t)1<<27; /* 1 GiB each array, 3 GiB working set. */
    double *a=aligned_alloc(64,n*sizeof(double));
    double *b=aligned_alloc(64,n*sizeof(double));
    double *c=aligned_alloc(64,n*sizeof(double));
    if(!a||!b||!c) return 2;
    int counts[]={1,8,32,64};
    puts("{\"array_bytes\":1073741824,\"working_set_bytes\":3221225472,\"units\":\"decimal GB/s, algorithmic read+write bytes\",\"stream\":[");
    for(int ti=0;ti<4;ti++) {
        omp_set_num_threads(counts[ti]);
        #pragma omp parallel for schedule(static)
        for(size_t i=0;i<n;i++){a[i]=1;b[i]=2;c[i]=0;}
        double copy[5],write[5],triad[5];
        for(int rep=-1;rep<5;rep++) {
            double t=now();
            #pragma omp parallel for schedule(static)
            for(size_t i=0;i<n;i++) c[i]=a[i];
            double cp=now()-t;
            t=now();
            #pragma omp parallel for schedule(static)
            for(size_t i=0;i<n;i++) c[i]=7;
            double wr=now()-t;
            t=now();
            #pragma omp parallel for schedule(static)
            for(size_t i=0;i<n;i++) c[i]=a[i]+3*b[i];
            double tr=now()-t;
            if(rep>=0){copy[rep]=cp;write[rep]=wr;triad[rep]=tr;}
        }
        for(size_t i=0;i<n;i+=4096) if(c[i]!=7) return 3;
        double cp=median(copy,5),wr=median(write,5),tr=median(triad,5);
        printf("%s{\"threads\":%d,\"copy_s\":%.9f,\"copy_gbps\":%.4f,\"write_s\":%.9f,\"write_gbps\":%.4f,\"triad_s\":%.9f,\"triad_gbps\":%.4f}",ti?",\n":"",counts[ti],cp,2.0*n*sizeof(double)/cp/1e9,wr,n*sizeof(double)/wr/1e9,tr,3.0*n*sizeof(double)/tr/1e9);
        fflush(stdout);
    }
    puts("],\"checks\":\"sampled triad outputs correct\"}");
    return 0;
}
