# Full re-test: Voice fine-tuned run2
Model: `ft.tar.gz`; reference: Voice as shipped.

## 1. Blind benchmark, 320 mixes (paired vs shipped)
```
320 paired mixes: Voice fine-tuned run2 vs Voice as shipped
  PESQ                 shipped   2.799 | new   2.684 | diff -0.115 (p=1.8e-35)
  ESTOI                shipped   0.916 | new   0.911 | diff -0.005 (p=2.6e-45)
  SI-SDR               shipped  17.811 | new  17.362 | diff -0.448 (p=2.6e-19)
  DNSMOS OVRL          shipped   3.266 | new   3.276 | diff +0.010 (p=1.4e-05)
  DNSMOS SIG           shipped   3.516 | new   3.513 | diff -0.004 (p=9.9e-01)
  DNSMOS BAK           shipped   4.109 | new   4.136 | diff +0.027 (p=3.6e-32)
  voiceprint           shipped   0.902 | new   0.894 | diff -0.008 (p=7.8e-40)
  noise reduction dB   shipped -30.514 | new -34.195 | diff -3.681 (p=1.2e-49)
  set A PESQ shipped 2.747 -> new 2.636; noise in pauses -31.7 -> -35.6 dB
  set B PESQ shipped 2.851 -> new 2.733; noise in pauses -29.3 -> -32.8 dB
  sipping mixes, noise in pauses: ['-31.1->-34.3', '-27.4->-32.1', '-0.6->-19.4', '-26.3->-28.1', '-17.5->-21.7', '-21.6->-24.9', '-15.8->-33.7', '-28.1->-38.4']
```

## 2. Quiet-input set, 40 mixes (paired vs shipped)
```
40 paired mixes: Voice fine-tuned run2 (quiet input) vs Voice as shipped
  PESQ                 shipped   2.679 | new   2.587 | diff -0.091 (p=4.5e-04)
  ESTOI                shipped   0.903 | new   0.898 | diff -0.005 (p=3.8e-06)
  SI-SDR               shipped  17.170 | new  16.593 | diff -0.577 (p=7.0e-03)
  DNSMOS OVRL          shipped   3.156 | new   3.157 | diff +0.001 (p=7.3e-01)
  DNSMOS SIG           shipped   3.435 | new   3.427 | diff -0.008 (p=1.2e-01)
  DNSMOS BAK           shipped   4.142 | new   4.159 | diff +0.017 (p=5.8e-06)
  voiceprint           shipped   0.872 | new   0.863 | diff -0.008 (p=3.1e-08)
  noise reduction dB   shipped -27.333 | new -33.017 | diff -5.683 (p=3.1e-07)
  set A PESQ shipped 2.513 -> new 2.416; noise in pauses -29.5 -> -35.8 dB
  set B PESQ shipped 2.844 -> new 2.759; noise in pauses -25.2 -> -30.2 dB
  sipping mixes, noise in pauses: ['-25.0->-31.6', '-0.3->-38.6']
```

## 3. Word starts after pauses
```
engine                             | onsets | 0-50 ms kept: mean / worst 5 % / cut(<-6 dB) | 50-150 ms kept: mean / worst 5 % / cut
Voice as shipped                   |    304 |  -3.45 dB / -23.55 dB / 15.1 % |  -1.16 dB /  -5.34 dB /  4.6 %
Voice fine-tuned run2              |    304 |  -5.98 dB / -33.46 dB / 23.4 % |  -1.84 dB / -13.53 dB /  6.9 %
DPDFNet-8 (reference)              |    304 |  -3.93 dB / -24.26 dB / 13.8 % |  -2.09 dB / -16.90 dB /  6.2 %
```

## 4. The slurp clip (B_16_snr20, 8.30-8.40 s)
```
input slurp level -25.4 dB
Voice as shipped: slurp -26.0 dB (-0.6 dB vs input)
Voice fine-tuned run2: slurp -44.5 dB (-19.0 dB vs input)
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
| Voice fine-tuned run2 | 824 | 3.127 | 4.434 | 3.608 | 3.806 | 0.949 | 18.859 |
```

## 5c. VoiceBank+DEMAND, paired vs shipped
```
824 paired clips
PESQ   shipped 3.051 | new 3.127 | diff +0.076 (p=4.1e-71, new better on 653/824)
CSIG   shipped 4.283 | new 4.434 | diff +0.152 (p=5.6e-110, new better on 680/824)
CBAK   shipped 3.559 | new 3.608 | diff +0.049 (p=4.1e-85, new better on 693/824)
COVL   shipped 3.688 | new 3.806 | diff +0.118 (p=1.4e-104, new better on 723/824)
STOI   shipped 0.950 | new 0.949 | diff -0.001 (p=8.5e-08, new better on 347/824)
SI-SDR shipped 18.719 | new 18.859 | diff +0.140 (p=3.2e-24, new better on 535/824)
```

## 6. Your own recordings
```
1 YOUR VOICE + typing, USB mic - A raw.wav
  shipped  DNSMOS SIG 3.19 BAK 3.94 OVRL 2.83 | voiceprint vs raw 0.858 | speech -0.15 dB | quiet parts -10.7 dB
  new      DNSMOS SIG 3.28 BAK 4.07 OVRL 2.95 | voiceprint vs raw 0.832 | speech -0.33 dB | quiet parts -17.0 dB
  new vs shipped: difference -25.5 dB relative to the signal; voiceprint(new, shipped) 0.980
2 YOUR VOICE + typing, Zeb headset mic - A raw.wav
  shipped  DNSMOS SIG 3.48 BAK 4.12 OVRL 3.18 | voiceprint vs raw 0.979 | speech -0.18 dB | quiet parts -8.1 dB
  new      DNSMOS SIG 3.49 BAK 4.17 OVRL 3.22 | voiceprint vs raw 0.952 | speech -0.28 dB | quiet parts -12.2 dB
  new vs shipped: difference -19.5 dB relative to the signal; voiceprint(new, shipped) 0.982
8 your quiet room, USB mic - A raw.wav
  shipped  DNSMOS SIG 2.60 BAK 4.00 OVRL 2.04 | voiceprint vs raw 0.956 | speech -1.46 dB | quiet parts +40.2 dB
  new      DNSMOS SIG 2.72 BAK 4.05 OVRL 2.11 | voiceprint vs raw 0.951 | speech -7.23 dB | quiet parts +40.7 dB
  new vs shipped: difference -3.0 dB relative to the signal; voiceprint(new, shipped) 0.945
```

## 7. CPU per 10 ms frame (Voice's engine)
```
shipped  1 YOUR VOICE + typing, USB mic - A raw.w mean 2.632 ms, p99 4.580 ms per 10 ms frame
new      1 YOUR VOICE + typing, USB mic - A raw.w mean 2.685 ms, p99 4.664 ms per 10 ms frame
shipped  2 YOUR VOICE + typing, Zeb headset mic - mean 2.607 ms, p99 4.008 ms per 10 ms frame
new      2 YOUR VOICE + typing, Zeb headset mic - mean 2.607 ms, p99 4.159 ms per 10 ms frame
shipped  8 your quiet room, USB mic - A raw.wav   mean 2.692 ms, p99 4.744 ms per 10 ms frame
new      8 your quiet room, USB mic - A raw.wav   mean 2.681 ms, p99 4.368 ms per 10 ms frame
```
