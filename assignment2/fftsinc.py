import numpy as np
import matplotlib.pyplot as plt

T = 100
N = 1001
N1 = (N - 1) // 2
Ts = T / N1

n = np.arange(-N1, N1 + 1)
t = n * Ts
x = np.sinc(2 * t)  

plt.figure(figsize=(8, 4))
plt.plot(n, x)
plt.title("Part (a): x[n] vs n")
plt.xlabel("n")
plt.ylabel("x[n]")
plt.grid(True)
plt.show()

# (b)
X_fft = np.fft.fft(x)
X_fft_shifted = np.fft.fftshift(X_fft)

freq = np.fft.fftfreq(N, d=Ts)
freq_shifted = np.fft.fftshift(freq)

plt.figure(figsize=(8, 4))
plt.plot(freq_shifted, np.abs(X_fft_shifted))
plt.title("Part (b): |FFT[x[n]]| vs frequency")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude")
plt.grid(True)
plt.show()

# (c)

k = np.arange(N).reshape((N, 1))
n_idx = np.arange(N).reshape((1, N))
WN = np.exp(-2j * np.pi * k * n_idx / N)
X_manual = WN @ x
X_manual_shifted = np.fft.fftshift(X_manual)

plt.figure(figsize=(8, 4))
plt.plot(freq_shifted, np.abs(X_manual_shifted))
plt.title("Part (c): |Manual DFT[x[n]]| vs frequency")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude")
plt.grid(True)
plt.show()

# 繼續沿用 Part I 的設定
Tw = T / 2 
w = np.zeros_like(t)

mask = np.abs(t) <= (Tw / 2)
w[mask] = 0.5 * (1 + np.cos(2 * np.pi * t[mask] / Tw))

# (d) plot w[n] vs n
plt.figure(figsize=(8, 4))
plt.plot(n, w)
plt.title("Part (d): w[n] vs n (Hanning window)")
plt.xlabel("n")
plt.ylabel("w[n]")
plt.grid(True)
plt.show()

# (e) Compute y[n] = x[n] * w[n] and plot it
y = x * w

plt.figure(figsize=(8, 4))
plt.plot(n, y)
plt.title("Part (e): y[n] = x[n] * w[n] vs n")
plt.xlabel("n")
plt.ylabel("y[n]")
plt.grid(True)
plt.show()

# (f) FFT of y[n]
Y_fft = np.fft.fft(y)
Y_fft_shifted = np.fft.fftshift(Y_fft)

plt.figure(figsize=(8, 4))
plt.plot(freq_shifted, np.abs(Y_fft_shifted))
plt.title("Part (f): |FFT[y[n]]| vs frequency")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude")
plt.grid(True)
plt.show()
