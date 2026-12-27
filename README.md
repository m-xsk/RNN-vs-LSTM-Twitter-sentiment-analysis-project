# Tweet Sentiment Analysis: RNN vs LSTM

Binary sentiment classification on Sentiment140 (1.6 million tweets).

## Method
* Split: 80% train, 10% validation, 10% test
* Vocabulary of 20,000 words, sequences padded to 100 tokens
* Embedding (64), then SimpleRNN or LSTM (64), dropout 0.5, sigmoid output
* Adam, batch size 512, up to 3 epochs with early stopping

## Results
| Model | Test accuracy |
|-------|---------------|
| RNN   | 79.17%        |
| LSTM  | 82.55%        |

## Key finding
With zero padding after each tweet and no masking, the LSTM stayed at chance level (50%). Adding `mask_zero=True` fixed it.

## How to run
Open the notebook in Google Colab, select a GPU runtime and run all cells.
