## Scott McElfresh ICP 13

# DeepLearning_Lesson 6: Autoencoders

a. In this lesson we learned about autoencoders: their types and architectures. We focused primarily on implementing an image reconstruction autoencoder and a denoising autoencoder.

b. Our objective was to add a hidden layer to the autoencoder source code provided, train the model, run predictions on the data, and plot input images and reconstructed images. We were to perform the same procedures for the denoising source code. Additionally we were to plot history and loss functions of our models.

---

1b1. The first objective was to add a hidden layer to the source code and plot our reconstructed images and input images. Additionally we were to plot history and loss functions of the model.

## AutoEncoder Python Code with Added Layer:

![icp13_code1](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP13/images/icp13_code1.PNG?raw=true "icp13_code1")
![icp13_code2](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP13/images/icp13_code2.PNG?raw=true "icp13_code2")

1c1. Implementation: I appended the source code by creating an encoder and decoder model to easily run predictions on. The encoder creates a model from our encoded layer and our input_img. The alloys for easy plotting on our source images. A decoder model is created using the compressed encoding_dim and the last layer of of our trained autoencoder. From this predictions can be ran to generate reconstructed images.
I also changed the optimizer on the autoencoder to 'adam' because 'adadelta' had extremely high loss and noisy reconstructed images.

### Program running with 'adadelta' optimizer:
![adadelta_compression.png](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP13/images/adadelta_compression.png?raw=true "adadelta_compression.png")

### Implemented changes
```python
hidden_layer1 = Dense(128, activation='relu')(input_img)  # add hidden layer
encoded = Dense(encoding_dim, activation='relu')(hidden_layer1)

# Creating a model for encoder (predictions to display test images)
encoder = Model(input_img, encoded)
encoded_input = Input(shape=(encoding_dim,))

# Create a decoder model layer as the last layer from the autoencoder
decoder_layer = autoencoder.layers[-1]
# Create the decoder model
decoder = Model(encoded_input, decoder_layer(encoded_input))

# Create predictions

encoded_imgs = encoder.predict(x_test)
decoded_imgs = decoder.predict(encoded_imgs)

# Plot our images and reconstructions

n = 5  # How many images to display
plot1 = plt.figure(figsize=(16, 4))
for i in range(n):
    # Display original
    ax = plt.subplot(2, n, i + 1)
    plt.imshow(x_test[i].reshape(28, 28))
    plt.gray()
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)

    # Display reconstruction
    ax = plt.subplot(2, n, i + 1 + n)
    plt.imshow(decoded_imgs[i].reshape(28, 28))
    plt.gray()
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)

# Accuracy Plot

plot2 = plt.figure(2)
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.title('model accuracy')
plt.ylabel('accuracy')
plt.xlabel('epoch')
plt.legend(['train', 'validation'], loc='lower right')

# "Loss Plot"
plot3 = plt.figure(4)
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title('model loss')
plt.ylabel('loss')
plt.xlabel('epoch')
plt.legend(['train', 'validation'], loc='upper left')
plt.show()

```

Output: The additional hidden layer produced slightly improved images from the source (ran with adam optimizer). 

### Source output
![sourcemod_images.png](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP13/images/sourcemod_images.png?raw=true "sourcemod_images.png")

### With added hidden-layer output
![hidden_images.png](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP13/images/hidden_images.png?raw=true "hidden_images.png")

### output
![out.PNG](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP13/images/out.PNG?raw=true "out.PNG")

### Loss Plot
![hidden_loss.png](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP13/images/hidden_loss.png?raw=true "hidden_loss.png")

### Accuracy Plot

I don't understand why we were requested to create an accuracy plot. It doesn't make sense to me in context for our data or output.

![hidden_accuracy.png](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP13/images/hidden_accuracy.png?raw=true "hidden_accuracy.png")

1b2. Our next objective was to add a hidden layer to the denoising source code and plot our reconstructed denoised images and input images. Additionally we were to plot history and loss functions of the model.

1c2. Implementation: I performed the same procedure of creating an encoder and decoder model for easy prediction output and added the same hidden layer as in the autoencoder. 

## Denoising Autoencoder Python Code with Added Layer:

![icp13_denoise_code1](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP13/images/icp13_denoise_code1.PNG?raw=true "icp13_denoise_code1")
![icp13_denoise_code2](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP13/images/icp13_denoise_code2.PNG?raw=true "icp13_denoise_code2")

## Reconstructed Images
![denoise_images.png](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP13/images/denoise_images.png?raw=true "denoise_images.png")

### output
![denoise_out.PNG](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP13/images/denoise_out.PNG?raw=true "denoise_out.PNG")

### Loss Plot
![denoise_loss.png](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP13/images/denoise_loss.png?raw=true "denoise_loss.png")

### Accuracy Plot

![denoise_accuracy.png](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP13/images/denoise_accuracy.png?raw=true "denoise_accuracy.png")

1d. [Video Link](https://youtu.be/fJq3EM396WI).

1e. This assignment was challenging once again because the code taken directly from the slides yielded errors. The content was interesting though. Additionally, the references were for CNNs instead of information on autoencoders. 
***








