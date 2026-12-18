# Keras: три начина за изграждане на модели

## Sequential API
Най-простият начин: слоевете се нареждат един след друг в линеен стек.
```python
model = keras.Sequential([
    keras.Input(shape=(20,)),
    layers.Dense(64, activation="relu"),
    layers.Dense(1, activation="sigmoid"),
])
```
Подходящ е, когато има точно един вход, един изход и няма разклонения.

## Functional API
Позволява произволни графи: няколко входа, няколко изхода, споделени слоеве, разклонения и остатъчни връзки. Всеки слой се извиква като функция върху тензор:
```python
inputs = keras.Input(shape=(20,))
x = layers.Dense(64, activation="relu")(inputs)
out1 = layers.Dense(1, activation="sigmoid", name="churn")(x)
out2 = layers.Dense(1, name="revenue")(x)
model = keras.Model(inputs, [out1, out2])
```
Моделът с няколко изхода може да има различна функция на загубата за всеки изход и тегла на загубите (loss_weights).

## Subclassing API
Наследяваме keras.Model и пишем логиката в метода call(). Дава пълна гъвкавост (напр. цикли и условия в правата пропагация), но моделът е по-труден за инспектиране и сериализиране. Собствен слой се прави, като наследим keras.layers.Layer и дефинираме build() (създава теглата) и call().

## compile, fit, evaluate, predict
- model.compile(optimizer="adam", loss=..., metrics=["accuracy"]) – задава оптимизатор, загуба и метрики.
- model.fit(X, y, epochs=10, batch_size=32, validation_split=0.2) – обучение; връща обект History с кривите на загубата.
- model.evaluate(X_test, y_test) – оценка върху тестови данни.
- model.predict(X_new) – прогнози.

## Callbacks
Callback-ите се изпълняват по време на обучението:
- EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True) – спира, когато валидационната загуба спре да се подобрява.
- ModelCheckpoint – записва най-добрия модел на диска.
- ReduceLROnPlateau – намалява learning rate, когато метриката застине.
- TensorBoard – логове за визуализация.
Можем да напишем и собствен callback, като наследим keras.callbacks.Callback и предефинираме методи като on_epoch_end.

## Персонализиран цикъл на обучение
Когато fit() не стига (напр. GAN-ове), се пише собствен цикъл с tf.GradientTape: в контекста на лентата пресмятаме загубата, после tape.gradient(loss, model.trainable_variables) дава градиентите, а optimizer.apply_gradients(...) обновява теглата. Друг вариант е да предефинираме train_step() на модела и пак да ползваме fit().

## Записване на модели
model.save("model.keras") записва архитектура, тегла и състояние на оптимизатора в един файл; keras.models.load_model(...) го зарежда. Само теглата се записват със save_weights().
