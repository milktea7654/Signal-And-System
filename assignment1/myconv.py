import numpy as np
import matplotlib.pyplot as plt

def matrix_convolve(x, h):
    N1 = len(x)
    N2 = len(h)
    H = np.zeros((N1 + N2 - 1, N1))
    for j in range(N1):
        H[j:j+N2, j] = h
    y = H.dot(x)
    return y

def plot_stem(n, x, title):
    plt.figure()
    plt.stem(n, x)
    plt.title(title)
    plt.xlabel('n')
    plt.ylabel('Amplitude')
    plt.grid(True)

def main():
    n1 = np.arange(1, 40) 
    x1 = []
    for i in n1:
        if 1 <= i <= 20:
            x1.append(i)
        elif 21 <= i <= 39:
            x1.append(40 - i)
        else:
            x1.append(0)
    x1 = np.array(x1)

    n2 = np.arange(1, 11) 
    x2 = np.ones_like(n2)

    plot_stem(n1, x1, 'Signal x1[n]')
    plot_stem(n2, x2, 'Signal x2[n]')

    y_conv = np.convolve(x1, x2, mode='full')
    n_y_conv = np.arange(2, 2 + len(y_conv))
    plot_stem(n_y_conv, y_conv, 'Convolution using np.convolve (x1 * x2)')

    y_matrix = matrix_convolve(x1, x2)
    plot_stem(n_y_conv, y_matrix, 'Convolution using matrix method (x1 * x2)')

    n1_d = np.arange(1, 4)  
    x1_d = 3 ** n1_d        

    n2_d = np.arange(1, 6)  
    x2_d = 2 ** n2_d        
    plot_stem(n1_d, x1_d, 'Signal x1[n] = 3^n ')
    plot_stem(n2_d, x2_d, 'Signal x2[n] = 2^n ')

    y_conv_d = np.convolve(x1_d, x2_d, mode='full')
    n_y_conv_d = np.arange(2, 2 + len(y_conv_d))
    plot_stem(n_y_conv_d, y_conv_d, 'Convolution using np.convolve (new signals) ')

    y_matrix_d = matrix_convolve(x1_d, x2_d)
    plot_stem(n_y_conv_d, y_matrix_d, 'Convolution using matrix method (new signals) ')

    plt.show()

if __name__ == '__main__':
    main()
