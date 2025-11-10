from sklearn.model_selection import train_test_split

x =list(range(0,15))

y = [x * x for x in x]

x_train , x_test , y_train , y_test = train_test_split (x,y,train_size=0.8, test_size =0.2 , random_state =42)

print("x_train:", x_train)
print("y_train:", y_train)
print("x_test:", x_test)
print("y_test:", y_test)

print(" ")

