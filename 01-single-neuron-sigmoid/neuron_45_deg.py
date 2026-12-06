Data = []
import random
for i in range (1000):
    x1 = random.randint(-100, 100)/100
    x2 = random.randint(-100, 100)/100
    Data += [(x1,x2,1 if x2>x1 else 0)]

w1 = 0.2 # we will make it to a random number
w2 = -0.1
b = -0.2
alpha = 0.05

def sigmoid (x):
    import math
    if x > 100 :
        return 1
    if x < -100:
        return 0
    return 1 / (1+math.exp(-x))

def sigmoidprime (x):
    return (x * (1-x))

# --- Learn
for d in Data:
    y_hat = sigmoid (w1*d[0]+w2*d[1]+b)
    Loss = 0.5 * (y_hat - d[2])**2

    gamma = (y_hat - d[2])*sigmoidprime (y_hat)
    dL_dw1 = gamma * d[0]
    dL_dw2 = gamma * d[1]
    dL_db = gamma

    w1 -= alpha * dL_dw1
    w2 -= alpha * dL_dw2
    b -= alpha * dL_db

print (w1,w2,b)
x = (3,7)
print (f"The weights are {w1} and {w2}")
print (f"The probability of belonging to the cluster 1 for the input {x} is {sigmoid (w1*x[0]+w2*x[1]+b)}")
