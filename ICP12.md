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


1d. [Video Link](https://youtu.be/).

1e. This assignment was
***








