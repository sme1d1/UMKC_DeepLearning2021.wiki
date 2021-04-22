## Scott McElfresh ICP 12

# DeepLearning_Lesson 5  : LSTM

a. In this lesson we learned about 

b. Our objective was to make 

---

Problem 1 Python Code:

![icp12_code1](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP12/images/sent_code1.PNG?raw=true "sent_code1")
![icp12_code2](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP12/images/sent_code2.PNG?raw=true "sent_code2")
![icp12_code3](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP12/images/sent_code3.PNG?raw=true "sent_code3")


1b1. The first objective was to 

1c1. Implementation:

```python

```

Output: The model 
![out](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP12/images/out.PNG?raw=true "out")
![sent_out1](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP12/images/sent_out1.PNG?raw=true "sent_out1")
![sent_out2](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP12/images/sent_out2.PNG?raw=true "sent_out2")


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



1b3. Bonus

Python Code:

![icp11_bonuscode1](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP11/images/bonus_code.PNG?raw=true "icp11_bonuscode1")


1c3. Implementation: After loading out data set and defining our testing and training set, the model is loaded:

```python
model = load_model('cifar10_model.h5')
```
![icp11_bonuscode2](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP11/images/bonus_code2.PNG?raw=true "icp11_bonuscode2")

Output:
My first result was in a slightly lower accuracy validation 70.88% ran on one epoch from our saved training weights.

![bonus_out](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP11/images/bonus_out.PNG?raw=true "bonus_out")
![bonus_pics](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP11/images/bonus_pics.png?raw=true "bonus_pics")

 I was sure that the accuracy should be the same as the saved model so I looked up the issue and found how to correct it through an addition to the code (the issue was caused from the seed values).


```python
seed(7)# keras seed fixing
import tensorflow as tf
tf.random.set_seed(7)

```

I ran my full model again and saved it, getting an validation accuracy of 78.12% The saved model returned the same accuracy.

![bonus_out2](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP11/images/bonus_out2.PNG?raw=true "bonus_out2")
![bonus_pics2](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP11/images/bonus_pics2.png?raw=true "bonus_pics")


1d. [Video Link](https://youtu.be/gEhEWsz5PqA).

1e. This assignment was excellent. I learned how to effectively save and load models (presented in a previous lecture but I hadn't applied it yet). I also learned more about the composition of convolutional networks - this is especially helpful because it applies directly to my group project. The only major challenge with the assignment was that the source code wasn't functional to begin with (I think it was setup for a GPU). 
***








