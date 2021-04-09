Scott McElfresh

# Basics in Keras

a. In this lesson we learned about the composition of neural networks. We discussed their structure and how weights are changed through backpropagation with cost and loss functions. We looked at Gradient Descent: one method of optimization for neural networks. Additionally we looked a activation functions in the network and their uses. 

b. Our objective was to train a neural network against a handwriting dataset for digits. We were to plot the loss and and accuracy of the training and validation data and plot an image with the model's prediction of it. Additionally, we were to adjust layer counts, activation functions, and data scaling to see how it would affect the model's performance.

---

Problem 1 Python Code:

![icp9_code1](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP9/images/icp9_code1.PNG?raw=true "icp9_code1")
![icp9_code2](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP9/images/icp9_code2.PNG?raw=true "icp9_code2")


1b1. The first objective was to plot accuracy and loss of our training and validation data. I did this in the same way as in the previous assignment, using history.keys. 

1c1. Implementation: After fitting our data with a validation set:

```python
history = model.fit(train_data, train_labels_one_hot, batch_size=256, epochs=8, verbose=2, validation_data=(test_data, test_labels_one_hot))
```

, I printed the history keys to find out what keys to plot (history.hisotry.keys()). This resulted it 'accuracy', 'val_accuracy', 'loss', and 'val_loss'. I used these keys to then plot the training and validation loss and accuracy per epoch in two plots.

![icp9_code2](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP9/images/icp9_code2.PNG?raw=true "icp9_code2")

Output: The plots shows our validation accuracy to be around 97.6% with no overfitting occurring (overfitting eventually happens with more than 8 epoch with my network setup, shown by an inflection point validation loss rising while training data continues to fall).

![two_layers_lossplot](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP9/images/two_layers_lossplot.PNG?raw=true "two_layers_lossplot")
![two_layers_accplot](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP9/images/two_layers_accplot.PNG?raw=true "two_layers_accplot")
![two_layers_relu_output](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP9/images/two_layers_relu_output.PNG?raw=true "two_layers_relu_output")
***

1b2. Our next objective was to plot an image and do inferencing to check what the model would predict the image to be.

1c2. To implement this I created a plot using matplotlib.pysplot.imshow. For inference, I used: 

```python
infer = str(np.argmax(model.predict(test_data[0].reshape(1, 784))))
```
and labeled the image with its test label and the model prediction:

![single](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP9/images/single.PNG?raw=true "single")

Additionally I created a plot of twenty of the test images to see if any were being mislabeled when changes were made to the model.
![two_layers_infer](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP9/images/two_layers_infer.PNG?raw=true "two_layers_infer")

1b3. Next we were to add hidden lays and change our activation functions to see how it would affect our model. I got different results based on how many layers and which activations I used. Some setups overfitted quickly and others increased loss. After experimentation I found a setup that slightly reduced loss but started overfitting after 3 epochs.

1c3. ![more_layers_sigmoid_output](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP9/images/more_layers_sigmoid_output.PNG?raw=true "more_layers_sigmoid_output")
 ![more_layers_accuracyplot](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP9/images/more_layers_accuracyplot.PNG?raw=true "more_layers_accuracyplot")
 ![more_layers_lossplot](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP9/images/more_layers_lossplot.PNG?raw=true "more_layers_lossplot")

1b4. Finally we were to run the same code without scaling the images and check the performance. Not surprisingly, this increased our loss.

 ![unscaled_output](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP9/images/unscaled_output.PNG?raw=true "unscaled_output")
 ![unscaled_lossplot](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP9/images/unscaled_lossplot.PNG?raw=true "unscaled_lossplot")
 ![unscaled_accplot](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP9/images/unscaled_accplot.PNG?raw=true "unscaled_accplot")

1d. [Video Link](https://youtu.be/WSkU3Te5exw).

1e. In this assignment I mainly learned more about about the plot function because of my work with validation on the previous assignment. I do feel like the slides gave an in depth explanation of neural networks - it was very insightful. I didn't face any challenges in completing the assingment.
***








