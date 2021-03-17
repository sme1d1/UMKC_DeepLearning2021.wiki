Scott McElfresh

# Basics in Keras

a. In this lesson we learned about the composition of neural networks. We discussed their structure and how weights are changed through backpropagation with cost and loss functions. We looked at Gradient Descent: one method of optimization for neural networks. Additionally we looked a activation functions in the network and their uses. 

b. Our objective was to train a neural network against a handwriting dataset for digits. We were to plot the loss and and accuracy of the training and validation data and plot an image with the model's prediction of it. Additionally, we were to adjust layer counts, activation functions, and data scaling to see how it would affect the model's performance.

---

Problem 1 Python Code:

![icp9_code1](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP9/images/icp9_code1.PNG?raw=true "icp9_code1")
![icp9_code2](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP9/images/icp9_code2.PNG?raw=true "icp9_code2")


1b. The first objective was to plot accuracy and loss of our training and validation data. I did this in the same way as in the previous assignment, using history.keys. 

1c. Implementation: After fitting our data with a validation set:
history = model.fit(train_data, train_labels_one_hot, batch_size=256, epochs=8, verbose=2, validation_data=(test_data, test_labels_one_hot)), I printed the history keys to find out what keys to plot (history.hisotry.keys()). This resulted it 'accuracy', 'val_accuracy', 'loss', and 'val_loss'. I used these keys to then plot the training and validation loss and accuracy per epoch in two plots.

![icp9_code2](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP9/images/icp9_code2.PNG?raw=true "icp9_code2")

Output: The plots shows our validation accuracy to be around 97.6% with no overfitting occurring (overfitting eventually happens with more than 8 epoch with my network setup, shown by an inflection point validation loss rising while training data continues to fall).

![two_layers_lossplot](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP9/images/two_layers_lossplot.PNG?raw=true "two_layers_lossplot")
![two_layers_accplot](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP9/images/two_layers_accplot.PNG?raw=true "two_layers_accplot")
 

![8_1_fewlayers_loss_plot](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP8/images/8_1_fewlayers_loss_plot.PNG?raw=true "8_1_fewlayers_loss_plot")

![8_1_fewlayers_accuracy_plot](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP8/images/8_1_fewlayers_accuracy_plot.PNG?raw=true "8_1_fewlayers_accuracy_plot")

***

As requested, I added hidden layers to the neural network to see how accuracy was affected.

![8_1_manylayers_code](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP8/images/8_1_manylayers_code.PNG?raw=true "8_1_manylayers_code")

This resulted in the following output:

![8_1_output](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP8/images/8_1_output.PNG?raw=true "8_1_output")

![8_1_manylayers_loss_plot](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP8/images/8_1_manylayers_loss_plot.PNG?raw=true "8_1_manylayers_loss_plot")

![8_1_manylayers_accuracy_plot](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP8/images/8_1_manylayers_accuracy_plot.PNG?raw=true "8_1_manylayers_accuracy_plot")

The plots show that with more dense hidden layers, the model is overfitting much sooner (around 5 epochs) and we actually have a decrease in validation accuracy. Model accuracy increases but this is really just a result of overfitting. With enough layers and epochs, our accuracy would rise to 100% but this would just be fitting noise. At the inflection point, we have around the same accuracy as we did with fewer layers. 



***
1d. [Video Link](https://youtu.be/60-puL3R1no)

1e. This problem taught me the difference between predicted model accuracy and actual model accuracy using a validation set. Hidden layers must be assigned appropriately to the given data set to actually improve the neural net performance. As shown in previous assignments, data must be scaled appropriately for results to be meaningful due to correct feature weighting. 
***

2b. Part 2 and 3 of the assignment were to train our neural network on the breast cancer data set. To start, changes were needed on the dataset. Next we were to normalize the data and see how it affected accuracy. 
***

2c. Implementation: After loading the data set and creating a dataframe, I printed off a list of headers and checked for nulls in the data set. The diagnosis feature needed to be converted from categorical data to numerical. This was set as the response variable. Next the no-correlation 'id' feature and nulls were dropped from the dataset. I then created a normalized data set and two train_test_splits, one for the scaled data and one for the non-normalized data. 

Training the network against the non-normalized data set yielded the following results:

![8_2_unscaled_output](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP8/images/8_2_unscaled_output.PNG?raw=true "8_2_unscalled_output")

![8_2_unscaled_loss_plot](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP8/images/8_2_unscaled_loss_plot.PNG?raw=true "8_2_unscalled_loss_plot")

![8_2_unscaled_accuracy_plot](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP8/images/8_2_unscaled_accuracy_plot.PNG?raw=true "8_2_unscaled_accuracy_plot")

The results are noisy and unreliable as seen by the both the accuracy and loss plots. Normalization must be performed so featuring weight is correctly assessed. 

Scaling the data results is the following output:

![8_2_scaled_output](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP8/images/8_2_scaled_output.PNG?raw=true "8_2_scaled_output")

![8_2_scaled_loss_plot](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP8/images/8_2_scaled_loss_plot.PNG?raw=true "8_2_scaled_loss_plot")

![8_2_scaled_accuracy_plot](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP8/images/8_2_scaled_accuracy_plot.PNG?raw=true "8_2_scaled_accuracy_plot")

Normalizing our data increases accuracy and we get a good validation results before the model overfits of around 95% validation accuracy. 

Problem 2 Python Code:

![8_2_code1](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP8/images/8_2_code1.PNG?raw=true "8_2_code1")
![8_2_code2](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP8/images/8_2_code2.PNG?raw=true "8_2_code2")

2d.[Video Link](https://youtu.be/y9xUfR51NGI)

2e. This assignment again validated the importance of preformatting data. While not discussed in the lecture, validation data is important because it allows us evaluate our testing data and plot it. This in turn allows us to see when a model becomes overfitted. The employed methods always led to overfitting so I think another method may be needed in training our model - I'll continue researching this. The assignment didn't pose too many problems apart from needing to learn how to validate our testing data. I think without the visualization, it would be easy to think that your model was a perfect fit for your dataset - adding enough hidden layers and epochs eventually model loss would go towards zero and accuracy to one (100%) but this would just be an extreme overfit of the model. 
***







