// Eyub Celebioglu
#include <cstdio>
#include <cstdlib>

#include <iostream>
#include <fstream>
#include <sstream>

#include <chrono> // pour avoir les perfs

using namespace std;

#include "clutils.h"

// logique simple de multiplication de matrice ainsi que le calcule de la diag
int implementationCPU(int* a, int n){
    int* AA = new int[n*n];
    int N = n;


    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            AA[i*n+j] = 0;
            for (int k = 0; k < n; k++) {
                AA[i*n+j] += a[i*n+k] * a[k*n+j];
            }
        }
    }
    /*
    for(int i = 0; i < N; i++){
        for(int j = 0; j < N; j++){
            cout << AA[i*N+j] << " ";
        }
        cout << endl;
    }
    */

    int valeur_diagonale = 0;
    int trace = 0;

    for (int i = 0; i < n; i++) { 
        int valeur_diagonale = 0; 
        for (int j = 0; j < n; j++) { 
            valeur_diagonale += AA[i * n + j] * a[j * n + i];
            //cout << AA[i*N+j] << " diag ";
        }
        
        trace += valeur_diagonale;
    }

    return trace;
}

int main(int argc,char **argv)
{

    const char *clu_File = SRC_PATH "base.cl"; 

    cluInit();

    int etape = 1; // pour la reduction
    const int N = 1024; // taille pour le benchmark
    int taille_buffer = N * N;
    int* AA = new int[taille_buffer];
    int* diagonale = new int[N]; // obliger car au dessus de 16 bits donc on new

    /*
    int matrice[N*N] = {
    0, 1, 0, 0, 1, 0, 1, 0,
    1, 0, 0, 0, 1, 1, 0, 0,
    0, 0, 0, 0, 1, 1, 1, 1,
    0, 0, 0, 0, 1, 0, 0, 0,
    1, 1, 1, 1, 0, 0, 1, 0,
    0, 1, 1, 0, 0, 0, 1, 0,
    1, 0, 1, 0, 1, 1, 0, 0,
    0, 0, 1, 0, 0, 0, 0, 0
    };*/

    int* matrice = new int[taille_buffer];

    // init d'une matrice random pour benchlark cpu vs gpu
    // j'ai vue que cette matrice etait la meilleur pour les benchmark car on a des 1 partout et des 0 en diagonale
    // et on sur aussi qu on a graphe avec des triagnle partout et du coup il est obliger de faire des calcul pour tout le monde
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            int index = i * N + j;
            if (i == j) {
                matrice[index] = 0; // si diag alors = 0
            } 
            else {
                matrice[index] = 1;
            }
        }
    }


    // debut de chronometre
    auto debut_cpu = chrono::high_resolution_clock::now();

    int trace = implementationCPU(matrice, N);

    // fin du chronometre
    auto fin_cpu = chrono::high_resolution_clock::now();

    auto debut_gpu = chrono::high_resolution_clock::now();

    // on fait la multipication de matrice en premier temps 
    cl::Program *program = cluLoadProgram(clu_File);
    cl::Kernel  *kernel = cluLoadKernel(program, "multiplicationMatriceAA");

    
    cl::Buffer a_buffer(*clu_Context, CL_MEM_READ_WRITE, taille_buffer * sizeof(int)); // A[NxN]
    cl::Buffer AA_buffer(*clu_Context, CL_MEM_READ_WRITE, taille_buffer * sizeof(int)); // A^2[NxN]

    clu_Queue->enqueueWriteBuffer(a_buffer, true, 0, taille_buffer * sizeof(int), matrice);
    clu_Queue->enqueueWriteBuffer(AA_buffer, true, 0, taille_buffer * sizeof(int), matrice);

    kernel->setArg(0, a_buffer);
    kernel->setArg(1, N);
    kernel->setArg(2, AA_buffer);

    cl_int clerr = clu_Queue->enqueueNDRangeKernel(*kernel, cl::NullRange,  // recuperer du code exemple du CM adapter a mon code
        cl::NDRange(N,N));   
    cluCheckError(clerr, "Error running the kernel");

    clu_Queue->enqueueReadBuffer(AA_buffer, true, 0, taille_buffer* sizeof(int), AA);

    /*
    for(int i = 0; i < N; i++){
        for(int j = 0; j < N; j++){
            cout << AA[i*N+j] << " ";
        }
        cout << endl;
    }
    */

    // puis on determine la diagonal sans tout recalculer, jai deja expliquer la logique dans le code kernel
    cl::Kernel *kernel_diag = cluLoadKernel(program, "calculDiagonale");

    cl::Buffer diagonale_buffer(*clu_Context, CL_MEM_READ_WRITE, N * sizeof(int));

    clu_Queue->enqueueWriteBuffer(diagonale_buffer, true, 0, N * sizeof(int), diagonale);

    kernel_diag->setArg(0, a_buffer);      
    kernel_diag->setArg(1, AA_buffer);        
    kernel_diag->setArg(2, N);               
    kernel_diag->setArg(3, diagonale_buffer);

    clerr = clu_Queue->enqueueNDRangeKernel(*kernel_diag, cl::NullRange,  
        cl::NDRange(N));   
    cluCheckError(clerr, "Error running the kernel");

    clu_Queue->enqueueReadBuffer(diagonale_buffer, true, 0, N* sizeof(int), diagonale);

    /*
    for (int i = 0; i < N; i++){
        cout << diagonale[i] << " ";
    }
    */

    // puis on applique la reduction vue en CM (premiere algo) pour calculer le vecteur diagonale plus rapidement
    cl::Kernel  *kernel_reduction = cluLoadKernel(program, "reduction");

    cl::Buffer reduction_buffer(*clu_Context, CL_MEM_READ_WRITE, N * sizeof(int));
    
    clu_Queue->enqueueWriteBuffer(reduction_buffer, true, 0, N*sizeof(int), diagonale);
    
    while(etape < N) {

        kernel_reduction->setArg(0, reduction_buffer);
        kernel_reduction->setArg(1, etape);
        kernel_reduction->setArg(2, N);


        clerr = clu_Queue->enqueueNDRangeKernel(*kernel_reduction, cl::NullRange,  
            cl::NDRange(N));   
        cluCheckError(clerr, "Error running the kernel");

        etape = etape * 2; 
    }

    int trace_GPU = 0;
    clu_Queue->enqueueReadBuffer(reduction_buffer, true, 0, sizeof(int), &trace_GPU);  
    
    auto fin_gpu = chrono::high_resolution_clock::now();

    
    cout << "trace CPU : " << trace << endl;
    cout << "nb triangle CPU : " << trace/6 << endl;

    cout << "trace GPU : " << trace_GPU << endl;
    cout << "nb triangle GPU : " << trace_GPU/6 << endl;

    // calcul de la duree en ms
    auto duration_cpu = chrono::duration_cast<chrono::milliseconds>(fin_cpu - debut_cpu); // ms car pour 0.05 il affiche 0
    cout << "temps CPU : " << duration_cpu.count() << " ms" << endl;

    auto duration_gpu = chrono::duration_cast<chrono::milliseconds>(fin_gpu - debut_gpu); // ms car pour 0.05 il affiche 0
    cout << "temps GPU : " << duration_gpu.count() << " ms" << endl;

    return 0;
}


