#include <stddef.h>
#include "crumsort.h"

void CrumSortInt32(int* data, size_t n)
{
    crumsort_prim(data, n, 4);
}
