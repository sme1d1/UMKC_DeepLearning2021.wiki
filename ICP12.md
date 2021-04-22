## Scott McElfresh ICP 12

# DeepLearning_Lesson 5  : LSTM

a. In this lesson we learned about 

b. Our objective was to make 

---

Sentiment Detection Python Code:

![icp12_code1](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP12/images/sent_code1.PNG?raw=true "sent_code1")
![icp12_code2](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP12/images/sent_code2.PNG?raw=true "sent_code2")
![icp12_code3](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP12/images/sent_code3.PNG?raw=true "sent_code3")


1b1. The first objective was to 

1c1. Implementation:

```python

```

Output: The model 
![out](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP12/images/out.PNG?raw=true "out")

### Positive Input
![sent_out1](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP12/images/sent_out1.PNG?raw=true "sent_out1")
### Negative Input
![sent_out2](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP12/images/sent_out2.PNG?raw=true "sent_out2")
### Neutral Input
The neutral input resulted in a negative categorization. I think this is both due in large part to the model's accuracy (around 70%) but also the heavily imbalanced dataset: 16986 negative samples vs 6284 neutral samples. Neutral statements seem like they would be harder to categorize because whereas positive and negative statements are polarized, neutral statements have less specific categorical indicators. 


1b2. Our next objective was to 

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
Spam prediction Python Code:

![spam_code1](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP12/images/spam_code1.PNG?raw=true "spam_code1")
![spam_code2](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP12/images/spam_code2.PNG?raw=true "spam_code2")
![spam_code3](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP12/images/spam_code3.PNG?raw=true "spam_code3")


Output: 
## Gridsearch CV on spam code
![gridsearchcv](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP12/images/gridsearchcv_spam.PNG?raw=true "gridsearchcv")

## Checking spam and non-spam inputs
![spam_out1](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP12/images/spam_out1.PNG?raw=true "spam_out1")
![spam_out2](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP12/images/spam_out2.PNG?raw=true "spam_out1")

## Pre-Gridsearch history

![spam_acc](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP12/images/spam_acc.PNG?raw=true "spam_acc")
![spam_loss](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP12/images/spam_loss.PNG?raw=true "spam_loss")

## Post-Gridsearch history

![spam_acc2](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP12/images/spam_acc2.PNG?raw=true "spam_acc2")
![spam_loss2](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP12/images/spam_loss2.PNG?raw=true "spam_loss2")

1d. [Video Link](https://youtu.be/).

1e. This assignment was
***








