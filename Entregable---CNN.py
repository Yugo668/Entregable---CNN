import tensorflow as tf
import numpy as np
import tensorflow_datasets as tfds
import matplotlib.pyplot as plt

(ds_train, ds_test), ds_info = tfds.load(
    'mnist',
    split=['train[:80%]', 'train[80%:]'],
    as_supervised=True,
    with_info=True
)

def preprossesing(image, label):
    image= tf.image.resize(image, (28,28))
    image= tf.cast(image, tf.float32)/255.0
    image = tf.expand_dims(image, axis=-1)
    return image, label

train_ds= ds_train.map(preprossesing).shuffle(10000).batch(32).prefetch(1)
test_ds= ds_test.map(preprossesing).batch(32).prefetch(1)

for imgs, labels in train_ds.take(1):
  for i in range(6):
    plt.subplot(2,3,i+1)
    plt.imshow(tf.squeeze(imgs[i]), cmap='gray')
    plt.title(f"Etiqueta: {labels[i].numpy()}")
    plt.axis('off')

model = tf.keras.models.Sequential([
    tf.keras.layers.Conv2D(16, (3,3), activation='relu', input_shape=(28,28,1)),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(32, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(64, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(10, activation='softmax')
])

model.summary()

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

history = model.fit(train_ds, validation_data=test_ds, epochs=5)

plt.figure()
plt.plot(history.history['accuracy'], label='accuracy')
plt.plot(history.history['val_accuracy'], label='val_accuracy')
plt.grid()
plt.legend()
plt.show()

for img, label in test_ds.take(1):
    pred = model.predict(img)
    plt.imshow(tf.squeeze(img[0]), cmap='gray')
    plt.title(f"Predicción: {np.argmax(pred[0])}")
    plt.axis('off')
    plt.show()