#include <stdio.h>
#include <stdlib.h>

/* Tenths of a degree Celsius to tenths of a degree Fahrenheit, rounded to the
 * nearest tenth, halves away from zero. */
static long fahrenheit(long tenths)
{
    long scaled = tenths * 9;
    return (scaled + (scaled < 0 ? -2 : 2)) / 5 + 320;
}

int main(int argc, char **argv)
{
    if (argc != 2) {
        fprintf(stderr, "usage: convert CELSIUS\n");
        return 2;
    }
    double celsius = strtod(argv[1], NULL);
    long result = fahrenheit((long)(celsius * 10 + (celsius < 0 ? -0.5 : 0.5)));
    printf("%s%ld.%ld\n", result < 0 ? "-" : "", labs(result) / 10, labs(result) % 10);
    return 0;
}
