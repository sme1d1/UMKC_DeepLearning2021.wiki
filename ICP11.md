Scott McElfresh

# DeepLearning_Lesson4  : Image Classification with CNN  - ICP 11

a. In this lesson we learned about the word embedding for natural language processing. Deep learning algorithms can't process raw text or strings, so they must be converted into a form that can be understood, namely a numerical representation. This can be done in a number of ways but there are two main categories: Frequency Based and Prediction based word encoding. Frequency based methods like TF-IDF (term frequency-inverse document frequency) compute scores for word relevance by the number of times they appear in a document and by how frequently they appear in other documents. Prediction based methods like word2vec look at a word relative to its neighboring words or vice versa to determine how words relate and generate a vector to represent the word. Ideas (gender, status, etc.) can be encoded into vector direction changes to create a mapping of how words relate to each other. Additionally, the lecture discussed overfitting of models.

b. Our objective was to correct three errors in a program for sentiment analysis of a labeled IMDB dataset. Then we were to add layers to see how accuracy was affected. Finally we were to categorize a 20_newgroup dataset with our program.

---

Problem 1 Python Code:

![icp10_code1](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP10/images/icp10_code1.JPG?raw=true "icp9_code1")
![icp10_code2](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP10/images/icp10_code2.JPG?raw=true "icp9_code2")


1b1. The first objective was to correct the inaccuracies in our given source code. The first correction was made to the input_dim in: 

```python
model.add(layers.Dense(300, input_dim=(training_set_shape[1]), activation='relu'))
```
I set this to training_set_shape[1] which I defined and then checked the value of:

```python
X_train, X_test, y_train, y_test = train_test_split(sentences, y, test_size=0.25, random_state=1000)
training_set_shape = X_train.shape
print(training_set_shape)  # find our input dimension 
```
This game me samples and our number of words [*, V] (75000, 2000). This also matches 

```python
tokenizer = Tokenizer(num_words=2000)
```

The next change was made to: 
```python
model.add(layers.Dense(60000, activation='softmax'))
```
The matrix size was calculated as [N x V] where N is the number of dimensions we represent our word in (300) and V our number of words (2000). 300 x 2000 = 60000. 

Finally the activation was changed to softmax. It is appropriate because softmax gives us probabilities per label which corresponds to how we're classifying our text input. 


Output: The plots shows our validation accuracy to be around 51% with the model starting to overfit after 2 epochs. I tried to reduce the overfitting by employing dropout on the layers, but this yielded minimal success. This accuracy isn't much better than a coin toss so the model needs improvement.

![icp10_acc](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP10/images/icp10_acc.JPG?raw=true "icp10_acc150")
![icp10_acc5](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP10/images/icp10_acc5.png?raw=true "icp10_acc5")
![icp10_loss5](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP10/images/icp10_loss5.png?raw=true "icp10_loss5")


1b2. Our next objective was to test to see if adding hidden layers would improve accuracy. I tried a multiple of differently sized layers but none seemed to improve accuracy.

1c2. Implementation:

```python
model.add(layers.Dense(300, input_dim=(training_set_shape[1]), activation='relu'))
model.add(Dropout(0.2))  # trying to remove some over-fitting on model
model.add(layers.Dense(600, activation='relu'))
model.add(Dropout(0.2))
```

Output:
![icp10_acc150](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP10/images/icp10_acc150.JPG?raw=true "icp10_acc150")
![icp10_acc600](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP10/images/icp10_acc600.JPG?raw=true "icp10_acc600")

1b3. Finally we were to categorize a dataset from 20_newsgroups with our program.

Python Code:

![icp10_code1](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP10/images/icp10_3_code1.PNG?raw=true "icp10_3_code1")
![icp10_code2](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP10/images/icp10_3_code2.PNG?raw=true "icp10_3_code2")

1c3. Implementation:
To apply the code to the new dataset, I loaded several newsgroup categories into a dataset and extracted the labels.

```python
newsgroups = fetch_20newsgroups(shuffle=True)
categories = ('sci.med', 'sci.space', 'alt.atheism', 'talk.religion.misc',
              'talk.politics.misc', 'soc.religion.christian')
remove = ('headers', 'footers', 'quotes')
train_data = fetch_20newsgroups(subset='train', categories=categories,
                                remove=remove, return_X_y=True)

test_data = fetch_20newsgroups(subset='test', categories=categories,
                               shuffle=True, random_state=42)

# print(train_data[0])
# print(train_data[1])
sentences = train_data[0]  # return_X_y gives us data and target
y = train_data[1]
```

Apart from the dataset change, the only difference in code was that I used a smaller batch size due to the smaller amount of training data.
```python
history = model.fit(X_train, y_train, epochs=15, verbose=True, validation_data=(X_test, y_test), batch_size=64)
```

Output:
This resulted in a decent accuracy of around 71% as seen in the output plots.

![icp10_3acc](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP10/images/icp10_3acc.png?raw=true "icp10_3acc")
![icp10_3loss](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP10/images/icp10_3loss.png?raw=true "icp10_3loss")
![icp10_3_out](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP10/images/icp10_3_out.JPG?raw=true "icp10_3_out")


1d. [Video Link](https://youtu.be/wMRsobHrBb0).

1e. In this assignment I learned more about the different activation functions and why sparse_categorical_crossentropy was preferential for this model. 
Additionally I feel like I understand more about natural language processing. The only main challenge I had was figuring out how to apply the code to the newsgroup dataset but once I knew the objective, it was much easier.
***








