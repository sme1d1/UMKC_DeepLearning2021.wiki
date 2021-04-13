Scott McElfresh ICP 11

# DeepLearning_Lesson4  : Image Classification with CNN

a. In this lesson we learned about 

b. Our objective was to make changes to the source code provided and see how performance changed from adding different layers. Then we were to display predictions for the first four images (I created a plot of the first six) and verify if the model predictions were accurate. Additionally we were to visualize loss and accuracy using the history object. Finally were to create our modified program but used the saved model, for the bonus question.

---

Problem 1 Python Code:

![icp11_code1](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP11/images/1_code1.PNG?raw=true "icp11_code1")
![icp11_code2](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP11/images/1_code2.PNG?raw=true "icp11code2")


1b1. The first objective was to evaluate the performance of our source code program. The source code didn't run as given so I had to make the following modifications. Additionally I added plots for the images with predictions, loss, and accuracy.

1c1. Implementation:

```python
K.set_image_dim_ordering('th')
# was changed to :
K.set_image_data_format('channels_last')

# and 
model.add(Conv2D(32, (3, 3), input_shape=(3, 32, 32), padding='same', activation='relu', kernel_constraint=maxnorm(3)))
# was changed to:
model.add(
    Conv2D(32, (3, 3), input_shape=X_train.shape[1:], padding='same', activation='relu', kernel_constraint=maxnorm(3)))

# for plots the following code was added:
print("Categories: 0: airplane, 1: automobile, 2: bird, 3: cat, 4: deer, 5: dog, 6: frog, 7: horse, 8: ship, 9: truck")

result = np.argmax(model.predict(X_test), axis=-1)  # create array of predicted categories

labelsAndTrainingImages = list(zip(X_test, y_test))
# plot images and their labels

for index, (image, label) in enumerate(labelsAndTrainingImages[:6]):
    plt.subplot(2, 3, index + 1)
    plt.imshow(image, interpolation='nearest')
    plt.title("Label " + '%i' % result[index])

# Plot accuracy
plot2 = plt.figure(2)
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.title('model accuracy')
plt.ylabel('accuracy')
plt.xlabel('epoch')
plt.legend(['train', 'validation'], loc='lower right')

# "Loss Plot"
plot3 = plt.figure(3)
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title('model loss')
plt.ylabel('loss')
plt.xlabel('epoch')
plt.legend(['train', 'validation'], loc='upper left')
plt.show()

```

Output: 

![icp11_out1](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP11/images/1_out.PNG?raw=true "icp11_out1")
![icp11_acc1](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP11/images/1_acc.png?raw=true "icp11_acc1")
![icp11_loss1](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP11/images/1_loss.png?raw=true "icp11_loss1")
![icp11_pics1](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP11/images/1_pics.png?raw=true "icp11_pics1")

1b2. Our next objective 

1c2. Implementation:

![icp11_code1b](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP11/images/2_code1.PNG?raw=true "icp11_code1b")
![icp11_code2b](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP11/images/2_code2.PNG?raw=true "icp11code2b")
![icp11_code3b](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP11/images/2_code3.PNG?raw=true "icp11code3b")

```python
..
```

Output:
![icp11_out2](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP11/images/2_out.PNG?raw=true "icp11_out2")
![icp11_acc2](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP11/images/2_acc.png?raw=true "icp11_acc2")
![icp11_loss2](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP11/images/2_loss.png?raw=true "icp11_loss2")
![icp11_pics2](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP11/images/2_pics.png?raw=true "icp11_pics2")

1b3. Bonus

Python Code:

![icp11_bonuscode1](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP11/images/bonus_code.PNG?raw=true "icp11_bonuscode1")


1c3. Implementation:


```python

```

Output:
This resulted in 

![bonus_out](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP11/images/bonus_out.PNG?raw=true "bonus_out")
![bonus_pics](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP11/images/bonus_pics.png?raw=true "bonus_pics")


1d. [Video Link](https://youtu.be/).

1e. In this assignment I learned 
***








