# Raw outputs

Printed by the notebook cells, copied unchanged. Chance is 25%. Majority-class rate is 35.4% for Session 1 (see the R0 output for Session 2).

## SESSION 1 (held-out Session 1, 1,085 clips, 28 dialogs)

### N3: report conditions vs noise-adapted classifier
```
N = 1085 clips, 28 dialogs

condition                                             clean %  PGD-10 %
undefended, joint classifier (report)                    54.0       1.9
noise-only, joint classifier (report)                    44.1      41.8
purifier + joint classifier (report)                     33.4      33.1
undefended, noise-adapted classifier                     55.1       1.6
NOISE-ONLY, noise-adapted classifier                     49.3      46.6

PGD: NA noise-only minus report purifier       +13.5 pts   dialog-bootstrap 95% CI [+5.0, +21.7]
clean: NA noise-only minus report purifier     +15.9 pts   dialog-bootstrap 95% CI [+7.4, +23.9]
PGD: NA noise-only minus joint noise-only       +4.8 pts   dialog-bootstrap 95% CI [-0.7, +10.6]
clean: NA noise-only minus joint noise-only     +5.2 pts   dialog-bootstrap 95% CI [-0.5, +11.0]

predicted-class counts [neu,hap,sad,ang]:
  noise-adapted clean             [295, 179, 344, 267]
  noise-adapted clean_noise_only  [302, 332, 197, 254]
  noise-adapted pgd_noise_only    [290, 342, 203, 250]
```

### N4: adaptive EoT-PGD on noise-only (K=10, 30 steps, full set)
```
EoT-PGD  K=10  steps=30  eps=0.008   N=1085 clips, 28 dialogs
non-adaptive PGD-10, noise-only defence (N2)        46.6%   Wilson 95% [43.7, 49.6]
ADAPTIVE EoT-PGD, noise-only defence                26.3%   Wilson 95% [23.7, 29.0]
adaptive EoT-PGD, classifier without noise          31.5%   Wilson 95% [28.8, 34.3]
adaptive minus non-adaptive: -20.4 pts, dialog-bootstrap 95% CI [-23.2, -17.9]
predicted [neu,hap,sad,ang] under adaptive attack: [247, 335, 230, 273]
```

### N5: adaptive EoT-PGD on the purifier (100 clips only)
```
ADAPTIVE EoT-PGD on the purifier (report)  K=5  steps=20  N=100 clips, 25 dialogs
clean (joint classifier, no defence)              58.0%   Wilson 95% [48.2, 67.2]
non-adaptive PGD-10 on purifier                   39.0%   Wilson 95% [30.0, 48.8]
ADAPTIVE EoT-PGD on purifier                      36.0%   Wilson 95% [27.3, 45.8]
adaptive audio, classifier without purifier       38.0%   Wilson 95% [29.1, 47.8]
adaptive minus non-adaptive: -3.0 pts, dialog-bootstrap 95% CI [-6.7, +0.0]
predicted [neu,hap,sad,ang] under adaptive attack: [0, 19, 70, 11]

noise-only (same K, steps, clips) under adaptive attack: 31.0%
noise-only minus purifier, both adaptive: -5.0 pts, dialog-bootstrap 95% CI [-18.0, +7.6]
```

### N8: accuracy vs epsilon (adversarial-training RECIPE 1 vs noise-only)
```
N = 1085 clips.   chance 25%, majority-class rate 35.4%
  epsilon |          adv-trained, PGD-50x3 |      noise-only, EoT K=10 s=30
    clean |                          53.2% |                          49.7%
    0.001 |             11.2% [ 9.4, 13.2] |             47.0% [44.1, 50.0]
    0.002 |              9.5% [ 7.9, 11.4] |             45.2% [42.2, 48.1]
    0.004 |              8.3% [ 6.8, 10.1] |             39.8% [36.9, 42.8]
```
Note: The notebook also printed 'adversarial training 26.5% at eps 0.008'. That figure came from a single weak attack and is withdrawn. See N9 for the per-clip worst case (5.0%).


### N9: adversarial-training RECIPE 1, per-clip worst case
```
single attacks:  pgd10_0.008 28.7%  pgd50_0.008 26.5%  pgd50_0.004 8.3%  pgd50_0.002 9.5%  pgd50_0.001 11.2%
worst case over all attacks (valid upper bound at eps 0.008): 5.0%   Wilson 95% [3.8, 6.4]
monotone check (should not increase with eps): 11.2% -> 9.5% -> 8.3% -> 26.5%
```
The 26.5% single attack at eps 0.008 is a weak attack, because accuracy rises as eps grows. The worst case over all attacks is 5.0%.


### N7c: adversarial training, batch-norm frozen (recipe 2)
```
N = 1085 clips. chance 25%, majority-class rate 35.4%. Model: adv_trained_bnfrozen_seed0
clean                               51.1%  [48.1, 54.0]

 epsilon |        single PGD-50x3 |   worst case over all attacks with eps <= this
   0.001 |   4.8% [ 3.7,  6.2] |   4.8% [ 3.7,  6.2]
   0.002 |   2.9% [ 2.1,  4.1] |   2.2% [ 1.5,  3.3]
   0.004 |   2.9% [ 2.1,  4.1] |   1.4% [ 0.8,  2.3]
   0.008 |  21.0% [18.7, 23.5] |   0.6% [ 0.3,  1.3]

predicted class counts [neu,hap,sad,ang]: {'clean': [101, 416, 396, 172], 'pgd_0.001': [150, 385, 361, 189], 'pgd_0.002': [230, 359, 267, 229], 'pgd_0.004': [265, 355, 208, 257], 'pgd_0.008': [494, 327, 8, 256]}

CRITERION (pre-set): (a) clean > 35.4%: PASS (51.1%)   (b) worst case at eps 0.008 > 25%: FAIL (0.6%)   (c) monotone within 1 pt: FAIL [(0.004, 0.008, 18.06)]
=> adversarial training does NOT meet the criterion: report it as a failed baseline / limitation
```

## SESSION 2 (held-out Session 2, 1,023 clips, 30 dialogs; final-epoch base classifier)

### R3: non-adaptive evaluation
```
clean               54.7%   predicted [neu,hap,sad,ang] [344, 343, 152, 184]
clean_noise_only    48.0%   predicted [neu,hap,sad,ang] [661, 238, 23, 101]
pgd_no_defence       0.0%   predicted [neu,hap,sad,ang] [140, 287, 210, 386]
pgd_noise_only      43.3%   predicted [neu,hap,sad,ang] [656, 232, 38, 97]
```

### R4: adaptive EoT-PGD on noise-only (K=10, 30 steps, full set)
```
EoT-PGD  K=10  steps=30  eps=0.008   N=1023 clips, 30 dialogs
non-adaptive PGD-10, noise-only defence (N2)        43.3%   Wilson 95% [40.3, 46.4]
ADAPTIVE EoT-PGD, noise-only defence                 8.0%   Wilson 95% [6.5, 9.8]
adaptive EoT-PGD, classifier without noise          26.5%   Wilson 95% [23.9, 29.3]
adaptive minus non-adaptive: -35.3 pts, dialog-bootstrap 95% CI [-41.0, -29.3]
predicted [neu,hap,sad,ang] under adaptive attack: [354, 259, 299, 111]
```
