## Benchmarks

## First test run
Benchmark Results given after initial test run with synthetic dataset based on simpler STT data as given in the jsonl files

**Model Used**: distilbert-base-uncased

| Entity      | Precision | Recall | F1    |
| ----------- | --------- | ------ | ----- |
| CITY        | 1.000     | 1.000  | 1.000 |
| CREDIT_CARD | 1.000     | 1.000  | 1.000 |
| DATE        | 0.939     | 0.939  | 0.939 |
| EMAIL       | 1.000     | 1.000  | 1.000 |
| LOCATION    | 0.980     | 0.980  | 0.980 |
| PERSON_NAME | 1.000     | 1.000  | 1.000 |
| PHONE       | 1.000     | 1.000  | 1.000 |

Macro-F1: 0.988 

PII-only metrics: P=0.990 R=0.990 F1=0.990 
Non-PII metrics: P=0.991 R=0.991 F1=0.991

Latency over 50 runs (batch_size=1): 
    p50: 2.14 ms 
    p95: 2.72 ms

## Second Test Run
Results given after run on a more complex, more noisy synthetic dataset

**Model Used**: distilbert-base-uncased

| Entity          | Precision | Recall | F1    |
| --------------- | --------- | ------ | ----- |
| **CITY**        | 0.824     | 0.913  | 0.866 |
| **CREDIT_CARD** | 0.677     | 0.875  | 0.764 |
| **DATE**        | 0.737     | 0.903  | 0.812 |
| **EMAIL**       | 0.455     | 0.484  | 0.469 |
| **LOCATION**    | 0.880     | 0.917  | 0.898 |
| **PERSON_NAME** | 0.832     | 0.898  | 0.863 |
| **PHONE**       | 0.719     | 0.821  | 0.767 |




Macro-F1: 0.777

PII-only metrics: P=0.725 R=0.822 F1=0.770
Non-PII metrics: P=0.842 R=0.914 F1=0.877
Latency over 50 runs (batch_size=1):
    p50: 2.09 ms
    p95: 2.75 ms

| Metric         | Before    | After Heavy Noise | Δ Change |
| -------------- | --------- | ----------------- | -------- |
| Macro-F1       | **0.988** | **0.777**         | ▼ -21%   |
| PII Precision  | **0.990** | **0.725**         | ▼ -26%   |
| EMAIL F1       | **1.000** | **0.469**         | ▼ -53%   |
| CREDIT_CARD F1 | **1.000** | **0.764**         | ▼ -24%   |
| PHONE F1       | **1.000** | **0.767**         | ▼ -23%   |
| DATE F1        | **0.939** | **0.812**         | ▼ -13%   |
| PERSON_NAME F1 | **1.000** | **0.863**         | ▼ -14%   |

Overall there is a decrease in precision in classifying all labels especially in emails.
```json
{"id": "utt_000007", "text": "call me on 125-674-6807 i i mean live in bangalore", "entities": [{"start": 11, "end": 23, "label": "PHONE"}, {"start": 41, "end": 50, "label": "CITY"}]}
{"id": "utt_000008", "text": "pleajse send this to rita um sharma his email is ritasharma@outlookcom", "entities": [{"start": 49, "end": 72, "label": "EMAIL"}]}
{"id": "utt_000009", "text": "meet me by the rhi-river tomorrow", "entities": []}
{"id": "utt_000010", "text": "i was in chennai on october 8th two zero one five and met kavita singh", "entities": [{"start": 9, "end": 16, "label": "CITY"}, {"start": 20, "end": 49, "label": "DATE"}, {"start": 58, "end": 70, "label": "PERSON_NAME"}]}
{"id": "utt_000011", "text": "ca-call me on six two two six eight three eight eight five one i live in delhi", "entities": [{"start": 14, "end": 62, "label": "PHONE"}, {"start": 73, "end": 78, "label": "CITY"}]}
{"id": "utt_000012", "text": "meet me by the river tomorrow", "entities": [{"start": 8, "end": 20, "label": "LOCATION"}]}
{"id": "utt_000013", "text": "rita lsingh lives in the market and his i mean phone number is like472-779-0104", "entities": [{"start": 18, "end": 31, "label": "LOCATION"}, {"start": 67, "end": 79, "label": "PHONE"}]}
{"id": "utt_000014", "text": "i was in mumbai on two zero two two september and met megha menon", "entities": [{"start": 9, "end": 15, "label": "CITY"}, {"start": 19, "end": 45, "label": "DATE"}, {"start": 54, "end": 65, "label": "PERSON_NAME"}]}
{"id": "utt_000015", "text": "my creditcard number is 6773 5925 5562 58-5881 and my email is anitegupta@examplecom", "entities": []}
{"id": "utt_000016", "text": "the card expiring on 5th of may jwo zero one seven i 3348 4344 3757 5844 contact vijay gupta", "entities": [{"start": 53, "end": 72, "label": "CREDIT_CARD"}, {"start": 81, "end": 92, "label": "PERSON_NAME"}]}
{"id": "utt_000017", "text": "reach rdta sharma at 65-651-801-7046 on two zero one nine february um", "entities": [{"start": 24, "end": 36, "label": "PHONE"}, {"start": 40, "end": 66, "label": "DATE"}]}
{"id": "utt_000018", "text": "vijay rao lives inthe maet vand his phone number is 678-544-5877", "entities": [{"start": 0, "end": 9, "label": "PERSON_NAME"}, {"start": 52, "end": 64, "label": "PHONE"}]}
{"id": "utt_000019", "text": "call me on two one eight five zero one six three one fi-five i live in bangalore", "entities": [{"start": 71, "end": 80, "label": "CITY"}]}
```


Above are certain samples of the newer more complex dataset generated. But the problem becomes apparent that numbers, special characters shouldn't appear in STT datasets.

## Third Test Run

The issue with the synthetic dataset was fixed. Given below are a list of samples that are generated from the newer synthetic dataset generator

```json
`{"id": "utt_000137", "text": "call me on nine three five four four nine two six eight three i live in bangalore", "entities": [{"start": 11, "end": 61, "label": "PHONE"}, {"start": 72, "end": 81, "label": "CITY"}]}`
`{"id": "utt_000138", "text": "contact dev reddy at dev dot reddy at yahoo dot com for details", "entities": [{"start": 8, "end": 17, "label": "PERSON_NAME"}, {"start": 21, "end": 51, "label": "EMAIL"}]}`
`{"id": "utt_000139", "text": "i was in mumbai on oc october first two zero two four and met dev gupta", "entities": [{"start": 9, "end": 15, "label": "CITY"}, {"start": 19, "end": 50, "label": "DATE"}, {"start": 59, "end": 68, "label": "PERSON_NAME"}]}`
`{"id": "utt_000140", "text": "reach vijay singh at one eight two fo four two two four one two four on january first two ze zero one six", "entities": [{"start": 6, "end": 17, "label": "PERSON_NAME"}, {"start": 21, "end": 65, "label": "PHONE"}, {"start": 69, "end": 99, "label": "DATE"}]}`
`{"id": "utt_000141", "text": "my credit card number is three eight two four nine six seven one eight three two five eight two three eight and my email is arjun dot ku kumar at gmail dot com", "entities": [{"start": 25, "end": 107, "label": "CREDIT_CARD"}, {"start": 124, "end": 156, "label": "EMAIL"}]}`
`{"id": "utt_000142", "text": "my credit card nu number is eight seven six eight one one eight zero seven one five six nine five six two and my email is anita dot menon at outlook dot com", "entities": [{"start": 25, "end": 102, "label": "CREDIT_CARD"}, {"start": 119, "end": 153, "label": "EMAIL"}]}`
`{"id": "utt_000143", "text": "reach rita sh sharma at six eight seven five zero six three five one nine on th of april two zero one seven", "entities": [{"start": 6, "end": 17, "label": "PERSON_NAME"}, {"start": 21, "end": 70, "label": "PHONE"}, {"start": 74, "end": 105, "label": "DATE"}]}`
`{"id": "utt_000144", "text": "my credit card number is one two zero seven zero four nine six one one zero eight zero four six six and my email is dev dot singh at ex example dot com", "entities": [{"start": 25, "end": 99, "label": "CREDIT_CARD"}, {"start": 116, "end": 148, "label": "EMAIL"}]}`
`{"id": "utt_000145", "text": "my credit ca card nu number is three three three one five three seven seven nine five nine nine five nine four six and my email is dev dot singh at example dot com", "entities": [{"start": 25, "end": 108, "label": "CREDIT_CARD"}, {"start": 125, "end": 157, "label": "EMAIL"}]}`
`{"id": "utt_000146", "text": "please send this to neha menon his email is neha dot menon at example dot com", "entities": [{"start": 20, "end": 30, "label": "PERSON_NAME"}, {"start": 44, "end": 77, "label": "EMAIL"}]}`
`{"id": "utt_000147", "text": "rita rao lives at the office and his phone number is five th three nine zero seven eight nine five six seven", "entities": [{"start": 0, "end": 8, "label": "PERSON_NAME"}, {"start": 15, "end": 28, "label": "LOCATION"}, {"start": 53, "end": 105, "label": "PHONE"}]}`
`{"id": "utt_000148", "text": "please send th this two neha patel his email is neha dot patel at example dot com", "entities": [{"start": 20, "end": 30, "label": "PERSON_NAME"}, {"start": 44, "end": 77, "label": "EMAIL"}]}`
`{"id": "utt_000149", "text": "you know i was in chennai on october th two zero one six and met vijay menon", "entities": [{"start": 9, "end": 16, "label": "CITY"}, {"start": 20, "end": 49, "label": "DATE"}, {"start": 58, "end": 69, "label": "PERSON_NAME"}]}`
`{"id": "utt_000150", "text": "the card expiring on july th two zero two one is eight seven four three zero two seven one six nine three eight five nine seven seven contact vijay rao", "entities": [{"start": 21, "end": 46, "label": "DATE"}, {"start": 50, "end": 134, "label": "CREDIT_CARD"}, {"start": 143, "end": 152, "label": "PERSON_NAME"}]}`
`{"id": "utt_000151", "text": "me meet me near the bus stop tomorrow", "entities": [{"start": 8, "end": 25, "label": "LOCATION"}]}`
`{"id": "utt_000152", "text": "contact ramesh kumar at ramesh dot kumar at example dot com for details", "entities": [{"start": 8, "end": 20, "label": "PERSON_NAME"}, {"start": 24, "end": 59, "label": "EMAIL"}]}`
`{"id": "utt_000153", "text": "my credit card number is six four nine seven one eight nine two four one nine five six two five two and my email is suresh dot rao at yahoo dot com", "entities": [{"start": 25, "end": 99, "label": "CREDIT_CARD"}, {"start": 116, "end": 147, "label": "EMAIL"}]}`
`{"id": "utt_000154", "text": "i paid with card two seven zero one seven one three zero two three two one two nine eight three on october th two zero two five in chennai", "entities": [{"start": 17, "end": 95, "label": "CREDIT_CARD"}, {"start": 99, "end": 129, "label": "DATE"}, {"start": 133, "end": 140, "label": "CITY"}]}`
`{"id": "utt_000155", "text": "anita rao lives next too the library and his phone number is one six nine two three six four five eight seven", "entities": [{"start": 0, "end": 9, "label": "PERSON_NAME"}, {"start": 16, "end": 35, "label": "LOCATION"}, {"start": 60, "end": 108, "label": "PHONE"}]}`
```

**Model Used**: distilbert-base-uncased
| Entity      | Precision | Recall | F1    |
| ----------- | --------- | ------ | ----- |
| CITY        | 0.438     | 0.431  | 0.434 |
| CREDIT_CARD | 0.192     | 0.192  | 0.192 |
| DATE        | 0.060     | 0.061  | 0.060 |
| EMAIL       | 0.383     | 0.383  | 0.383 |
| LOCATION    | 0.958     | 0.958  | 0.958 |
| PERSON_NAME | 0.569     | 0.492  | 0.528 |
| PHONE       | 0.455     | 0.472  | 0.463 |

Macro-F1: 0.431 


PII-only metrics: P=0.326 R=0.315 F1=0.320 
Non-PII metrics: P=0.580 R=0.573 F1=0.576 
Latency over 50 runs (batch_size=1): 
    p50: 2.37 ms 
    p95: 4.06 ms

## Fourth Run

**Model Used**: bert-base-uncased

| Entity      | Precision | Recall | F1    |
| ----------- | --------- | ------ | ----- |
| CITY        | 0.429     | 0.415  | 0.422 |
| CREDIT_CARD | 0.192     | 0.192  | 0.192 |
| DATE        | 0.064     | 0.061  | 0.062 |
| EMAIL       | 0.393     | 0.400  | 0.397 |
| LOCATION    | 0.958     | 0.958  | 0.958 |
| PERSON_NAME | 0.564     | 0.492  | 0.525 |
| PHONE       | 0.463     | 0.472  | 0.467 |

Macro-F1: 0.432

PII-only metrics: P=0.332 R=0.317 F1=0.325
Non-PII metrics: P=0.575 R=0.562 F1=0.568
Latency over 50 runs (batch_size=1):
  p50: 4.52 ms
  p95: 5.49 ms

| Entity      | Distil F1 | BERT-base F1 | Δ Change |
| ----------- | --------- | ------------ | -------- |
| CITY        | 0.434     | 0.422        | ▼ -0.012 |
| CREDIT_CARD | 0.192     | 0.192        | 0.000    |
| DATE        | 0.060     | 0.062        | ▲ +0.002 |
| EMAIL       | 0.383     | 0.397        | ▲ +0.014 |
| LOCATION    | 0.958     | 0.958        | 0.000    |
| PERSON_NAME | 0.528     | 0.525        | ▼ -0.003 |
| PHONE       | 0.463     | 0.467        | ▲ +0.004 |

| Model      | Macro-F1 |
| ---------- | -------- |
| DistilBERT | 0.431    |
| BERT-base  | 0.432    |

| Model     | PII-F1 |
| --------- | ------ |
| Distil    | 0.320  |
| BERT-base | 0.325  |

| Model     | p95     |
| --------- | ------- |
| Distil    | 4.06 ms |
| BERT-base | 5.49 ms |


This does not improve from the Distilbert at all and is only slowing down the latency.

## Fifth Run



| Entity      | Distil F1 | BERT-base F1 | RoBERTa F1 | Best?            |
| ----------- | --------- | ------------ | ---------- | ---------------- |
| CITY        | 0.434     | 0.422        | 0.434      | = Distil/RoBERTa |
| CREDIT_CARD | 0.192     | 0.192        | 0.179      | Distil/BERT      |
| DATE        | 0.060     | 0.062        | 0.051      | BERT             |
| EMAIL       | 0.383     | 0.397        | 0.393      | BERT             |
| LOCATION    | 0.958     | 0.958        | 0.958      | All equal        |
| PERSON_NAME | 0.528     | 0.525        | 0.512      | Distil           |
| PHONE       | 0.463     | 0.467        | 0.459      | BERT             |

Macro-F1: 0.427

PII-only metrics: P=0.316 R=0.312 F1=0.314
Non-PII metrics: P=0.580 R=0.573 F1=0.576
Latency over 50 runs (batch_size=1):
  p50: 4.79 ms
  p95: 6.03 ms


Roberta also doesn't improve much on this.
