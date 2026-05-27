import cv2
import math
import numpy as np
import turtle

zoneC=[[0,200,0],[200,0,0],[200,200,0]]

class XY:
    def __init__(self,x,y):
        self.x=x
        self.y=y

    def move(self,x,y):
        self.x+=x
        self.y+=y

    def adjList(self):
        out=[]
        for x in [-1,0,1]:
            for y in [-1,0,1]:
                if x!=0 or y!=0:
                    out.append(XY(x,y))
        return out
    
    def distanceTo(self,xy2):
        return math.sqrt((abs(self.x-xy2.x)**2)+(abs(self.y-xy2.y)**2))

class RGB():
    def __init__(self,red:bytes,green:bytes,blue:bytes):
        self.R=bytes(red)
        self.G=bytes(green)
        self.B=bytes(blue)


class cCriteria:
    def __init__(self,colour1:RGB,colour2:RGB):
        self.colour1=colour1
        self.colour2=colour2
    
    def test(self,inColour:RGB):
        return (((self.colour1.R <= inColour.R and inColour.R <= self.colour2.R) or (self.colour2.R <= inColour.R and inColour.R <= self.colour1.R)) and
                ((self.colour1.G <= inColour.G and inColour.G <= self.colour2.G) or (self.colour2.G <= inColour.G and inColour.G <= self.colour1.G)) and
                ((self.colour1.B <= inColour.B and inColour.B <= self.colour2.B) or (self.colour2.B <= inColour.B and inColour.B <= self.colour1.B)))

class floodzone:
    def __init__(self):
        self.image=[[False for x in range(sizeX)] for y in range(sizeY)]
        self.area=0
        self.heading=0
        self.center=XY(0,0)
        self.closestXY=XY(1000,1000)
    
    def floodSelf(self,image:list):
        #flooding
        txy=XY(0,0)
        while image[txy.y][txy.x]==False:
            txy.x+=1
            if txy.x==sizeX:
                txy.y+=1
                txy.x=0
        image,self=floodPixel(image,self,txy)
        return image
    
    def findHeading(self):
        for x in range(sizeX):
            for y in range(sizeY):
                if not self.image[y][x]:
                    if self.center.distanceTo(XY(x,y))<self.center.distanceTo(self.closestXY):
                        self.closestXY=XY(x,y)
        print(abs(self.center.x-self.closestXY.x))
        print(self.center.distanceTo(self.closestXY))
        print((
            (abs(self.center.x-self.closestXY.x))/
            (self.center.distanceTo(self.closestXY))
        ))
        self.heading=math.degrees(math.atan(
            (self.center.y-self.closestXY.y)/
            (self.center.x-self.closestXY.x)
        ))
        '''self.heading=math.acos(
            (abs(self.center.x-self.closestXY.x))/
            (self.center.distanceTo(self.closestXY))
        )'''



def floodPixel(image:list[list[bool]],floodZ:floodzone,xy:XY):
    floodZ.image[xy.y][xy.x]=True
    floodZ.center=XY(((floodZ.area*floodZ.center.x)+xy.x)/(floodZ.area+1),((floodZ.area*floodZ.center.y)+xy.y)/(floodZ.area+1))
    floodZ.area+=1
    for x in [1,-1,0]:
        for y in [-1,1,0]:
            try:
                if x!=0 or y!=0:
                    if image[xy.y+y][xy.x+x] and not floodZ.image[xy.y+y][xy.x+x]:
                        image,floodZ=floodPixel(image,floodZ,XY(xy.x+x,xy.y+y))
            except:pass
    image[xy.y][xy.x]=False
    return image,floodZ

def display(inpt:list[list[bool]],windowLabel:str):
    Disp=[[[0,0,0] for x in range(sizeX)] for y in range(sizeY)]
    for x in range(sizeX):
        for y in range(sizeY):
            if inpt[y][x]:
                Disp[y][x]=[255,255,255]
    cv2.imshow(windowLabel, np.array(Disp,dtype='uint8'))
    

# Step 1: Read the image 
image = cv2.imread('Photo on 2025-03-20 at 19.56 #2.jpg') 

sizeX=36
sizeY=24

# Step 3: Convert the image to a 2D array 
raw_image_array = cv2.resize(image,(sizeX,sizeY))  # or use `image` for color 

cv2.imshow('Raw', raw_image_array)

#Convert raw data to mask with criteria

yellow=cCriteria(RGB(140,80,25),RGB(255,255,255))

mask=[[False for x in range(sizeX)] for y in range(sizeY)] 

#Mask to 'yellow'
for x in range(sizeX):
    for y in range(sizeY):
        mask[y][x]=yellow.test(RGB(
            raw_image_array[y][x][2],
            raw_image_array[y][x][1],
            raw_image_array[y][x][0]
        ))

display(mask,'Mask')

#shrink and disconnect
for i in range(3):
    shrink=[[False for x in range(sizeX)] for y in range(sizeY)]
    for x in range(sizeX):
        for y in range(sizeY):
            if mask[y][x]:
                edge=False
                for Dx in [-1,0,1]:
                    for Dy in [-1,0,1]:
                        try:
                            if Dx!=0 or Dy!=0:
                                if mask[y+Dy][x+Dx]==False:
                                    edge=True
                        except:pass
                if not edge:
                    shrink[y][x]=True
    mask=shrink

display(shrink,'Shrink')

zones=[]

while shrink!=[[False for x in range(sizeX)] for y in range(sizeY)]:
    currentFlood=floodzone()
    shrink=currentFlood.floodSelf(shrink)
    currentFlood.findHeading()
    zones.append(currentFlood)

print(len(zones),"zone(s)")

for i in range(len(zones)):
    print("Zone",i)
    Disp=[[[0,0,0] for x in range(sizeX)] for y in range(sizeY)]
    for x in range(sizeX):
        for y in range(sizeY):
            if zones[i].image[y][x]:
                raw_image_array[y][x]=[(0.5*zoneC[i%3][0])+(0.5*raw_image_array[y][x][0]),
                                       (0.5*zoneC[i%3][1])+(0.5*raw_image_array[y][x][1]),
                                       (0.5*zoneC[i%3][2])+(0.5*raw_image_array[y][x][2])
                                       ]

    print("Center:",zones[i].center.x,zones[i].center.y)
    print("Area:",zones[i].area)
    print("Edge Point:",currentFlood.closestXY.x,currentFlood.closestXY.x)
    print("Heading:",currentFlood.heading)
    raw_image_array[round(zones[i].center.y)][round(zones[i].center.x)]=[0,0,255]
    raw_image_array[int(zones[i].closestXY.y)][int(zones[i].closestXY.x)]=[0,255,0]

cv2.imshow("Final", np.array(raw_image_array,dtype='uint8'))

cv2.waitKey(0)
# closing all open windows
cv2.destroyAllWindows()

