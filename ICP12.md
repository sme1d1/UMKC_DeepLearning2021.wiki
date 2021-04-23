## Scott McElfresh ICP 12

# DeepLearning_Lesson 5  : LSTM

a. In this lesson we learned about the differences between feed forward neural networks (FNN) recurrent neural networks (RNN), as well as long short-term memory (LSTM - a type of RNN). The also reviewed a method of hyperparameter optimization with GridsearchCV. 

b. Our objective was to run source code on a political twitter data set to predict sentiment and to test new inputs on the model. We were to apply GridsearchCV optimization on our model. Finally we were to apply the code to perform spam prediction on a spam dataset. 

---

## Sentiment Detection Python Code:

![icp12_code1](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP12/images/sent_code1.PNG?raw=true "sent_code1")
![icp12_code2](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP12/images/sent_code2.PNG?raw=true "sent_code2")
![icp12_code3](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP12/images/sent_code3.PNG?raw=true "sent_code3")


1b1. The first objective was to save a model of our trained sentiment analysis program and test new input against it.

1c1. Implementation: I applied a couple additional regular expressions to help refine the data. I also reviewed the data set composition to determine if it was balanced between samples of negative, neutral, and positive statements. It turn out to be heavily dominated with negative statements. To save the model I used the .save method. I also created a section to test input statements and get print the results of the sentiment analysis. 

```python

## Regex 
data['text'] = data['text'].apply((lambda x: re.sub('\S*@\S*\s?', '', x)))
data['text'] = data['text'].apply((lambda x: re.sub('\s+', ' ', x)))

## Check data set composition
print("Number of positive samples: ")
print(data[data['sentiment'] == 'Positive'].size)
print("Number of neutral samples: ")
print(data[data['sentiment'] == 'Neutral'].size)
print("Number of neutral samples: ")
print(data[data['sentiment'] == 'Negative'].size)

## Saving the model
model.save('ICP12_model.h5')

## Loading the model
model = load_model('ICP12_model.h5')

## Sentiment analysis on new input

newtext = ['Everything is awesome']
# newtext = ['A circle is round']
#newtext = ['Everything is horrible']
print(newtext)
newtext = tokenizer.texts_to_sequences(newtext)
newtext = pad_sequences(newtext, maxlen=28, dtype='int32', value=0)
sentiment = model.predict(newtext, batch_size=1, verbose=2)[0]

print("Predictions\n ")
print("Negative: [1,0,0], Neutral: [0,1,0], Positive: [0,0,1]")
print(sentiment)
if sentiment[0] > sentiment[1] and sentiment[0] > sentiment[2]:
    print("Negative prediction")
elif sentiment[1] > sentiment[0] and sentiment[1] > sentiment[2]:
    print("Neutral prediction")
elif sentiment[2] > sentiment[0] and sentiment[2] > sentiment[1]:
    print("Positive prediction")

```

Output: The model ended up with a validation accuracy of around 70% and the model would quickly overfit. I trained to only two epochs to avoid overfitting.

![out](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP12/images/out.PNG?raw=true "out")

## Positive Input
![sent_out1](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP12/images/sent_out1.PNG?raw=true "sent_out1")
## Negative Input
![sent_out2](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP12/images/sent_out2.PNG?raw=true "sent_out2")
## Neutral Input
The neutral input resulted in a negative categorization. I think this is both due in large part to the model's accuracy (around 70%) but also the heavily imbalanced dataset: 16986 negative samples vs 6284 neutral samples. Neutral statements seem like they would be harder to categorize because whereas positive and negative statements are polarized, neutral statements have less specific categorical indicators. 


1b2. Our next objective was to apply GridSearchCV on the model for hyperparameter optimization.

1c2. Implementation:

```python
model = KerasClassifier(build_fn=createmodel, verbose=0)
batch_size = [10, 20, 40]
epochs = [1, 2, 3]
param_grid = dict(batch_size=batch_size, epochs=epochs)
grid = GridSearchCV(estimator=model, param_grid=param_grid, n_jobs=-1)
grid_result = grid.fit(X_train, Y_train)
# summarize results
print("Best: %f using %s" % (grid_result.best_score_, grid_result.best_params_))
```

Output: 

GridsearchCV resulting in optimization for the model with a batch size of 10 and epochs of 2. The main limitation to this method is that parameters must be inputted (batch size to try and epochs) and the long time it takes to run each permutation. Adding parameters would get yield better results but the time to run increases exponentially.

![gridsearchcv](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP12/images/gridsearchcv.PNG?raw=true "gridsearchcv")
![source_acc2](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP12/images/source_acc2.PNG?raw=true "source_acc2")
![source_loss2](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP12/images/source_loss2.PNG?raw=true "source_loss2")

1b3. Our final objective was to apply our code a spam dataset (for spam vs non-spam (ham) prediction). 

1c3. Implementation: I addition to changing the dataset and preparing the data for it, I changed the model's activation function to sigmoid because we're dealing with only two categories. 

```python
#spam data load and prep
data = pd.read_csv('spam.csv')
# Keeping only the neccessary columns
data = data[['v2', 'v1']]
data['v2'] = data['v2'].apply(lambda x: x.lower())
data['v2'] = data['v2'].apply((lambda x: re.sub('[^a-zA-z0-9\s]', '', x)))
data['v2'] = data['v2'].apply((lambda x: re.sub('\S*@\S*\s?', '', x)))
data['v2'] = data['v2'].apply((lambda x: re.sub('\s+', ' ', x)))

for idx, row in data.iterrows():
    row[0] = row[0].replace('rt', ' ')

print("Number of ham samples: ")
print(data[data['v1'] == 'ham'].size)
print("Number of spam samples: ")
print(data[data['v1'] == 'spam'].size)


max_features = 2000
tokenizer = Tokenizer(num_words=max_features, split=' ')
tokenizer.fit_on_texts(data['v2'].values)
X = tokenizer.texts_to_sequences(data['v2'].values)
X = pad_sequences(X)
```
## Spam prediction Python Code:

![spam_code1](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP12/images/spam_code1.PNG?raw=true "spam_code1")
![spam_code2](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP12/images/spam_code2.PNG?raw=true "spam_code2")
![spam_code3](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP12/images/spam_code3.PNG?raw=true "spam_code3")


Output: 
## GridsearchCV on spam code
![gridsearchcv](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP12/images/gridsearchcv_spam.PNG?raw=true "gridsearchcv")

## Checking spam and non-spam inputs
![spam_out1](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP12/images/spam_out.PNG?raw=true "spam_out1")
![spam_out2](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP12/images/spam_out2.PNG?raw=true "spam_out1")

## Pre-GridsearchCV history

![spam_acc](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP12/images/spam_acc.png?raw=true "spam_acc")
![spam_loss](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP12/images/spam_loss.png?raw=true "spam_loss")

## Post-GridSearchCV history

![spam_acc2](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP12/images/spam_acc2.png?raw=true "spam_acc2")
![spam_loss2](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP12/images/spam_loss2.png?raw=true "spam_loss2")

1d. [Video Link](https://youtu.be/UzPxq4xs0-w).

1e. This assignment was challenging and frustrating because once again, code taken directly from the slides yielded errors. Additionally, the reference links largely didn't reflect the material and some were dead links.
***








