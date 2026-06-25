from roboflow import Roboflow
rf = Roboflow(api_key="IlZwPJCnIfbN2PAcqBHl")
project = rf.workspace("zouzo-ljtwj").project("pothole-ks92t")
version = project.version(1)
dataset = version.download("yolov8")