Scott McElfresh

# DeepLearning_Lesson3 : Word Embedding

a. In this lesson we learned about the word embedding for natural language processing. Deep learning algorithms can't process raw text or strings, so they must be converted into a form that can be understood, namely a numerical representation. This can be done in a number of ways but there are two main categories: Frequency Based and Prediction based word encoding. Frequency based methods like TF-IDF (term frequency-inverse document frequency) compute scores for word relevance by the number of times they appear in a document and by how frequently they appear in other documents. Prediction based methods like word2vec look at a word relative to its neighboring words or vice versa to determine how words relate and generate a vector to represent the word. Ideas (gender, status, etc.) can be encoded into vector direction changes to create a mapping of how words relate to each other. Additionally, the lecture discussed overfitting of models.

b. Our objective was to correct three errors in a program for sentiment analysis of a labeled IMDB dataset. Then we were to add layers to see how accuracy was affected. Finally we were to apply the program to a different data set **** EDIT THIS - how do we apply this to an unlabeled dataset *****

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


1c1. Implementation: 
![icp10_acc150](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP10/images/icp10_acc150.JPG?raw=true "icp10_acc150")
![icp10_acc5](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP10/images/icp10_acc5.PNG?raw=true "icp10_acc5")
![icp10_loss5](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP10/images/icp10_loss5.PNG?raw=true "icp10_loss5")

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








