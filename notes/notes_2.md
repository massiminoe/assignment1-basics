# notes for section 2

Timing the train_bpe v1:

`uv run /usr/bin/time -l python src/tokenizer.py`

@vocab = 1000
```
max@Mac assignment1-basics % uv run /usr/bin/time -l python src/tokenizer.py
pre_tokenize: 3.37s
m1 total: 3.18s
m2a total: 0.24s
m2b total: 2.37s
merge time: 5.81s
total: 9.21s
        9.23 real         9.08 user         0.09 sys
           128401408  maximum resident set size
                   0  average shared memory size
                   0  average unshared data size
                   0  average unshared stack size
                8164  page reclaims
                  27  page faults
                   0  swaps
                   0  block input operations
                   0  block output operations
                   0  messages sent
                   0  messages received
                   0  signals received
                  29  voluntary context switches
                5162  involuntary context switches
        214006227377  instructions retired
         38022338209  cycles elapsed
           118981160  peak memory footprint
```

@vocab = 2000
```
max@Mac assignment1-basics % uv run /usr/bin/time -l python src/tokenizer.py
pre_tokenize: 3.34s
m1 total: 6.13s
m2a total: 0.72s
m2b total: 4.76s
merge time: 11.62s
total: 14.99s
       15.01 real        14.89 user         0.08 sys
           128008192  maximum resident set size
                   0  average shared memory size
                   0  average unshared data size
                   0  average unshared stack size
                8166  page reclaims
                   0  page faults
                   0  swaps
                   0  block input operations
                   0  block output operations
                   0  messages sent
                   0  messages received
                   0  signals received
                   0  voluntary context switches
                3378  involuntary context switches
        346387629500  instructions retired
         61781346085  cycles elapsed
           118587944  peak memory footprint
```

@vocab = 5000
```
max@Mac assignment1-basics % uv run /usr/bin/time -l python src/tokenizer.py
pre_tokenize: 3.40s
m1 total: 13.24s
m2a total: 2.28s
m2b total: 10.81s
merge time: 26.34s
total: 29.77s
       29.80 real        29.51 user         0.18 sys
           130809856  maximum resident set size
                   0  average shared memory size
                   0  average unshared data size
                   0  average unshared stack size
                8332  page reclaims
                   7  page faults
                   0  swaps
                   0  block input operations
                   0  block output operations
                   0  messages sent
                   0  messages received
                   0  signals received
                   0  voluntary context switches
                9901  involuntary context switches
        668836825507  instructions retired
        121524474073  cycles elapsed
           121422400  peak memory footprint
```

@vocab = 10000
```
max@Mac assignment1-basics % uv run /usr/bin/time -l python src/tokenizer.py
pre_tokenize: 3.40s
m1 total: 21.30s
m2a total: 4.47s
m2b total: 18.31s
merge time: 44.11s
total: 47.54s
       47.57 real        47.12 user         0.26 sys
           130826240  maximum resident set size
                   0  average shared memory size
                   0  average unshared data size
                   0  average unshared stack size
                8334  page reclaims
                   7  page faults
                   0  swaps
                   0  block input operations
                   0  block output operations
                   0  messages sent
                   0  messages received
                   0  signals received
                  29  voluntary context switches
               13761  involuntary context switches
       1079103630252  instructions retired
        192702948565  cycles elapsed
           121193000  peak memory footprint
max@Mac assignment1-basics %
```

Plotting these (w/ codex)

![alt text](image.png)
