// Eyub Celebioglu
// mon but ici avec les kernels, cest de calculer en premier temps la multiplaction de matrice pour avoir A au carree (AA ou A^2) 
// puis ensuite retourner cette matrice a un autre kernel pour qu'il ne calcule que la diagonale de AAA (A^3) en calculant que les 
// les produit scalaire de la diagonale car calcule le reste des valeurs de la matrice est inutile pour la trace 
// donc on calcule que les AAA[0,0], AAA[1,1], AAA[2,2] etc ...
// puis on finit par additionner de maniere dynamique avec les algo qu'on a vue pendant le CM2 les valeur de diagonale 
// ici moi j'avais implementer reduction la semaine derniere, le premier algo facile car j'avais pas beaucoup de temps


__kernel void reduction(__global int* a, int etape, const int size){
	int id = get_global_id(0);

    int indice_mul = 2 * etape ; 

    if(id % indice_mul == 0){
        if(id + indice_mul <= size){
            a[id] = a[id] + a[id + etape]; 
        }
    }
}

__kernel void multiplicationMatriceAA(__global int* a, const int n,__global int* AA){
    int ligne = get_global_id(0); // thread pour les i 
    int colonne = get_global_id(1); // thread pour les j les renommee en ligne et cologne sont plus facile a comprendre

    int somme = 0;

    for(int k = 0; k < n; k++){
        somme += a[ligne * n + k] * a[k * n + colonne];
    }

    AA[ligne * n + colonne] = somme;

}

__kernel void calculDiagonale(__global int* a, __global int* AA, const int n, __global int* diagonale){
    int id = get_global_id(0); // 1D car reduction va travaille sur un vecteur 
    int somme = 0;

    for(int k = 0; k < n; k++){
        somme += a[id * n + k] * AA[k * n + id];
    }

    diagonale[id] = somme;

}