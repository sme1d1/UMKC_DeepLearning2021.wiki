Scott McElfresh ICP 11

# DeepLearning_Lesson4  : Image Classification with CNN


a. In this lesson we learned about 

b. Our objective was to 

---

Problem 1 Python Code:

![icp11_code1](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP11/images/1_code1.PNG?raw=true "icp11_code1")
![icp11_code2](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP11/images/1_code2.PNG?raw=true "icp11code2")


1b1. The first objective was to 

1c1. Implementation:

```python
..
```

Output: 

![icp11_out1](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP10/images/1_out.PNG?raw=true "icp11_out1")
![icp11_acc1](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP10/images/1_acc.png?raw=true "icp11_acc1")
![icp11_loss1](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP10/images/1_loss.png?raw=true "icp11_loss1")
![icp11_pics1](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP10/images/1_pics.png?raw=true "icp11_pics1")

1b2. Our next objective 

1c2. Implementation:

```python
..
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








