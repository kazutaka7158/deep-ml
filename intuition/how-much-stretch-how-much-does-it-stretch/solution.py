import numpy as np

def area_change(matrix):
    # matrix: [[a, b], [c, d]]; the across arrow lands on [a, c],
    # the up arrow on [b, d]
    # return how many times areas get bigger (negative if flipped over)
    area_of_F = (matrix[0][0] + matrix[0][1]) * (matrix[1][0] + matrix[1][1])
    area_of_F = area_of_F - matrix[0][0] * matrix[1][0] - matrix[0][1] * matrix[1][1] - 2 * (matrix[0][1]*matrix[1][0])
    return area_of_F
