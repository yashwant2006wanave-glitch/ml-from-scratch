| Dataset | Model | Metric | Custom stack | torch.optim + F.cross_entropy | \|diff\| | Final train loss (custom / torch) | max \|dparam\| |
|---|---|---|---:|---:|---:|---|---:|
| digits | Feedforward net | test accuracy | 0.9756 | 0.9756 | 0.0000 | 0.0551 / 0.0551 | 2.9e-02 |
| digits | CNN (custom im2col conv) | test accuracy | 0.9644 | 0.9644 | 0.0000 | 0.1381 / 0.1381 | 2.1e-05 |
| digits | LSTM (rows as steps) | test accuracy | 0.9667 | 0.9667 | 0.0000 | 0.0845 / 0.0845 | 1.7e-05 |
| digits | RNN (rows as steps) | test accuracy | 0.9444 | 0.9444 | 0.0000 | 0.0742 / 0.0742 | 8.3e-07 |
| iris | Feedforward net | test accuracy | 0.9778 | 0.9778 | 0.0000 | 0.0819 / 0.0819 | 4.0e-07 |
| wine | Feedforward net | test accuracy | 1.0000 | 1.0000 | 0.0000 | 0.0056 / 0.0056 | 4.3e-07 |
| breast_cancer | Feedforward net | test accuracy | 0.9532 | 0.9532 | 0.0000 | 0.0013 / 0.0013 | 8.3e-07 |
| synthetic reverse (len 6, 8 symbols) | Encoder-Decoder Transformer | sequence exact-match | 0.9707 | 0.9512 | 0.0195 | 0.0326 / 0.0040 | 1.5e-01 |
| synthetic reverse (len 6, 8 symbols) | Encoder-Decoder Transformer | token accuracy | 0.9941 | 0.9909 | 0.0033 | 0.0326 / 0.0040 | 1.5e-01 |
| synthetic copy (len 6, 8 symbols) | Encoder-Decoder Transformer | sequence exact-match | 0.9824 | 0.9805 | 0.0020 | 0.0006 / 0.0189 | 1.1e-01 |
| synthetic copy (len 6, 8 symbols) | Encoder-Decoder Transformer | token accuracy | 0.9971 | 0.9967 | 0.0003 | 0.0006 / 0.0189 | 1.1e-01 |

### Transformer trajectory equivalence (max |param diff|, custom vs torch.optim)

| Precision | step 1 | step 5 | step 20 | step 50 | step 100 | step 200 | step 400 | step 600 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| float32 | 1.2e-05 | 4.4e-05 | 1.7e-04 | 4.1e-03 | 1.4e-02 | 6.8e-02 | 9.3e-02 | 1.5e-01 |
| float64 | 2.6e-14 | 5.0e-14 | 1.7e-13 | 5.5e-13 | 9.0e-13 | 2.8e-11 | 6.3e-02 | 1.2e-01 |
