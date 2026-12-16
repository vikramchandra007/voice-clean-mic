# Full re-test: Voice fine-tuned run1
Model: `ft.tar.gz`; reference: Voice as shipped.

## 1. Blind benchmark, 320 mixes (paired vs shipped)
```
320 paired mixes: Voice fine-tuned run1 vs Voice as shipped
  PESQ                 shipped   2.799 | new   2.680 | diff -0.119 (p=3.6e-43)
  ESTOI                shipped   0.916 | new   0.913 | diff -0.003 (p=6.6e-27)
  SI-SDR               shipped  17.811 | new  17.249 | diff -0.562 (p=3.9e-33)
  DNSMOS OVRL          shipped   3.266 | new   3.281 | diff +0.015 (p=7.9e-12)
  DNSMOS SIG           shipped   3.516 | new   3.518 | diff +0.002 (p=9.9e-03)
  DNSMOS BAK           shipped   4.109 | new   4.135 | diff +0.027 (p=2.2e-29)
  voiceprint           shipped   0.902 | new   0.891 | diff -0.012 (p=4.3e-38)
  noise reduction dB   shipped -30.514 | new -33.869 | diff -3.355 (p=3.1e-42)
  set A PESQ shipped 2.747 -> new 2.636; noise in pauses -31.7 -> -34.5 dB
  set B PESQ shipped 2.851 -> new 2.724; noise in pauses -29.3 -> -33.2 dB
  sipping mixes, noise in pauses: ['-31.1->-35.7', '-27.4->-32.8', '-0.6->-2.2', '-26.3->-27.6', '-17.5->-23.0', '-21.6->-26.6', '-15.8->-22.9', '-28.1->-38.2']
```

## 2. Quiet-input set, 40 mixes (paired vs shipped)
```
40 paired mixes: Voice fine-tuned run1 (quiet input) vs Voice as shipped
  PESQ                 shipped   2.679 | new   2.554 | diff -0.125 (p=2.7e-08)
  ESTOI                shipped   0.903 | new   0.900 | diff -0.004 (p=3.6e-04)
  SI-SDR               shipped  17.170 | new  15.971 | diff -1.199 (p=8.7e-07)
  DNSMOS OVRL          shipped   3.156 | new   3.164 | diff +0.008 (p=8.4e-02)
  DNSMOS SIG           shipped   3.435 | new   3.437 | diff +0.003 (p=2.0e-01)
  DNSMOS BAK           shipped   4.142 | new   4.157 | diff +0.015 (p=7.6e-03)
  voiceprint           shipped   0.872 | new   0.862 | diff -0.009 (p=7.1e-04)
  noise reduction dB   shipped -27.333 | new -32.638 | diff -5.305 (p=7.3e-08)
  set A PESQ shipped 2.513 -> new 2.392; noise in pauses -29.5 -> -35.5 dB
  set B PESQ shipped 2.844 -> new 2.717; noise in pauses -25.2 -> -29.8 dB
  sipping mixes, noise in pauses: ['-25.0->-32.2', '-0.3->-1.7']
```

## 3. Word starts after pauses
```
engine                             | onsets | 0-50 ms kept: mean / worst 5 % / cut(<-6 dB) | 50-150 ms kept: mean / worst 5 % / cut
Voice as shipped                   |    304 |  -3.45 dB / -23.55 dB / 15.1 % |  -1.16 dB /  -5.34 dB /  4.6 %
Voice fine-tuned run1              |    304 |  -4.76 dB / -28.96 dB / 20.1 % |  -1.72 dB /  -8.50 dB /  6.2 %
DPDFNet-8 (reference)              |    304 |  -3.93 dB / -24.26 dB / 13.8 % |  -2.09 dB / -16.90 dB /  6.2 %
```

## 4. The slurp clip (B_16_snr20, 8.30-8.40 s)
```
input slurp level -25.4 dB
Voice as shipped: slurp -26.0 dB (-0.6 dB vs input)
Voice fine-tuned run1: slurp -27.2 dB (-1.7 dB vs input)
```

## 5a. VoiceBank+DEMAND processing
```
all engines done
```

## 5b. VoiceBank+DEMAND scores (whole table)
```
| Engine | n | PESQ | CSIG | CBAK | COVL | STOI | SI-SDR |
|---|---|---|---|---|---|---|---|
| Noisy (unprocessed) | 824 | 1.967 | 3.345 | 2.441 | 2.629 | 0.921 | 8.394 |
| Voice (DFN3-LL, fixed) | 824 | 3.051 | 4.283 | 3.559 | 3.688 | 0.950 | 18.719 |
| DFN3-LL, stock libDF gates | 824 | 2.508 | 4.012 | 3.233 | 3.268 | 0.930 | 17.224 |
| DFN3, Voice's fixed libDF | 824 | 3.095 | 4.310 | 3.575 | 3.714 | 0.945 | 18.931 |
| DFN3, stock libDF gates | 824 | 2.072 | 3.664 | 2.932 | 2.861 | 0.863 | 9.157 |
| RNNoise | 824 | 2.306 | 3.402 | 2.871 | 2.824 | 0.919 | 13.006 |
| DPDFNet-2 48k | 824 | 3.010 | 2.932 | 3.397 | 2.923 | 0.940 | 18.891 |
| DPDFNet-8 48k | 824 | 2.917 | 2.945 | 3.345 | 2.879 | 0.933 | 18.952 |
| Voice fine-tuned run1 | 824 | 3.138 | 4.416 | 3.600 | 3.801 | 0.949 | 18.703 |
```

## 5c. VoiceBank+DEMAND, paired vs shipped
```
824 paired clips
PESQ   shipped 3.051 | new 3.138 | diff +0.087 (p=2.3e-60, new better on 630/824)
CSIG   shipped 4.283 | new 4.416 | diff +0.134 (p=2.3e-88, new better on 621/824)
CBAK   shipped 3.559 | new 3.600 | diff +0.042 (p=1.1e-51, new better on 612/824)
COVL   shipped 3.688 | new 3.801 | diff +0.112 (p=4.3e-84, new better on 672/824)
STOI   shipped 0.950 | new 0.949 | diff -0.001 (p=4.5e-05, new better on 342/824)
SI-SDR shipped 18.719 | new 18.703 | diff -0.017 (p=1.9e-13, new better on 308/824)
```

## 6. Your own recordings
```
1 YOUR VOICE + typing, USB mic - A raw.wav
  shipped  DNSMOS SIG 3.19 BAK 3.94 OVRL 2.83 | voiceprint vs raw 0.858 | speech -0.15 dB | quiet parts -10.7 dB
  new      DNSMOS SIG 3.25 BAK 4.04 OVRL 2.92 | voiceprint vs raw 0.820 | speech -0.57 dB | quiet parts -23.0 dB
  new vs shipped: difference -21.1 dB relative to the signal; voiceprint(new, shipped) 0.957
2 YOUR VOICE + typing, Zeb headset mic - A raw.wav
  shipped  DNSMOS SIG 3.48 BAK 4.12 OVRL 3.18 | voiceprint vs raw 0.979 | speech -0.18 dB | quiet parts -8.1 dB
  new      DNSMOS SIG 3.47 BAK 4.15 OVRL 3.17 | voiceprint vs raw 0.945 | speech -0.30 dB | quiet parts -11.8 dB
  new vs shipped: difference -17.5 dB relative to the signal; voiceprint(new, shipped) 0.969
8 your quiet room, USB mic - A raw.wav
  shipped  DNSMOS SIG 2.60 BAK 4.00 OVRL 2.04 | voiceprint vs raw 0.956 | speech -1.46 dB | quiet parts +40.2 dB
  new      DNSMOS SIG 2.66 BAK 4.01 OVRL 2.07 | voiceprint vs raw 0.935 | speech -5.25 dB | quiet parts +39.7 dB
  new vs shipped: difference -4.3 dB relative to the signal; voiceprint(new, shipped) 0.932
```

## 7. CPU per 10 ms frame (Voice's engine)
```
shipped  1 YOUR VOICE + typing, USB mic - A raw.w mean 3.234 ms, p99 5.682 ms per 10 ms frame
new      1 YOUR VOICE + typing, USB mic - A raw.w mean 3.641 ms, p99 6.913 ms per 10 ms frame
shipped  2 YOUR VOICE + typing, Zeb headset mic - mean 3.989 ms, p99 6.648 ms per 10 ms frame
new      2 YOUR VOICE + typing, Zeb headset mic - mean 2.787 ms, p99 4.709 ms per 10 ms frame
shipped  8 your quiet room, USB mic - A raw.wav   mean 2.806 ms, p99 4.602 ms per 10 ms frame
new      8 your quiet room, USB mic - A raw.wav   mean 2.706 ms, p99 4.303 ms per 10 ms frame
```
