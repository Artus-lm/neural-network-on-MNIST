# Training a neural network on MNIST dataset 
by Artus Leo Marco Klemm, Lukas Müürsepp

Goal 1: Develop a Convolutional Neural Network (CNN) that extracts spatial features like lines and curves from raw image pixels, and then feeds those features into a fully connected dense network to classify the handwritten digit.

Goal 2: Achieve an accuracy of at least 97.5% on the test data and a good accuracy on our own handwriting.

### Map of the repo

- data.py holds all data manipulation functions
- model.py holds the model itself and what it does when
- train.py holds all the code needed for training a model, the weights of which it then saves in weights/
- test.py has code to test the model on unlabled test data and save the answers in a csv format as required by the kaggle competition: https://www.kaggle.com/competitions/digit-recognizer

### Repeating our analysis

if someone were to want to test out our model they would have to clone this repo and run the test.py file. The easiest way to test the performace is to submit the answers.csv file to the kaggle competition.
