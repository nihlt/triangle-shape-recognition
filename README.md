<!-- translated from ukrainian lang -->
[![ua](https://img.shields.io/badge/lang-ua-green.svg)](README_ua.md)

# triangle shape recognition

## main task: classify triangle from photo:
* =90 if right-angled
* <90 if acute
* \>90 if obtuse

## approach: python & openCV
* Adaptive binarization and noise filtering
* Finding contours and polygon approximation
* Calc angles via dot product of vectors
* Comparing results with self-calculated ones written in csv files

## classic run
clone, go to dir, `pip install -r requirements.txt`, `python main`

## results
### example for photo from tablet
![good_0](output/res0.png)
### example for photo from paper
![good_1](output/res1.png)
### console log
![console](output/console.png)

## potential improvements

### nested triangles that are close to each other

main problem in identifying such triangles - is filtering out duplicate triangles at close distance, which happens cause of searching them by borders.

during binarization color goes from black to white and back, which creates two triangles near each other. (meaning one is phantom)

to avoid this problem - approach of comparing triangle areas is used.
in code it is *DUPLICATE_AREA_THRESHOLD*

also what impacts strongly - bloating of triangle borders. this can create unnecessary intersection
![bad_2](output/res2.png)


### undrawn triangle edges
if corners are torn - openCV doesn't see closed figure.

here is option to bloat triangle sides. in this case possible to draw up small torn edges. 

but here is trade-off: increasing this value we lose ability to see triangles that are close to each other

![bad_3](output/res3.png)

### search for line intersections
also option to search exactly lines and find their intersection, making assumption that any segment is infinite line. 

but this is hassle and unpredictable for real photos, where noises can be. 
i tried to do this, but works only for ideal photos
![improve_0](output/improve0.png)
![improve_1](output/improve1.png)