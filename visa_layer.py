#!pip install scikit-learn
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

# #GPUの設定
# physical_devices = tf.config.list_physical_devices('GPU')
# if len(physical_devices) > 0:
#     for device in physical_devices:
#         tf.config.experimental.set_memory_growth(device, True)
#         print('{} memory growth: {}'.format(device, tf.config.experimental.get_memory_growth(device)))
# else:
#     print("Not enough GPU hardware devices available")

#import efficientnet.tfkeras
from tensorflow.keras.models import load_model
sys.path.append('..')
from keras.applications.imagenet_utils import decode_predictions
import keras
from keras import Model
#from efficientnet.keras import EfficientNetB0
#from efficientnet.keras import center_crop_and_resize, preprocess_input
from tensorflow.keras.applications import ResNet50


from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import MinMaxScaler
import pickle
import json
from tensorflow.keras.preprocessing.image import array_to_img,img_to_array,load_img
#from keras.optimizers import SGD, rmsprop, Adam
from sklearn.model_selection import train_test_split
import requests
#webhook_url = "https://hooks.slack.com/services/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"
webhook_url="https://hooks.slack.com/services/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"
import traceback
from sklearn import metrics
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True 
from matplotlib import pyplot as plt

import gc#目盛り関係

batch_size=32

def slack_message(text):
    try:
        requests.post(url=webhook_url,
                    data = json.dumps({
                        "text": text
                    }),
                    timeout=(10.0,10.0));
    except requests.exceptions.ConnectTimeout:
        return
###メイン制御処理###
try:
    #プロットデータの読み込み
    #f=np.load("./results/separate_plot1012.npz")#プロットデータの画像が入っています。
    #X_train,Y_train=f['SP_data'],f['SP_label']#プロットデータの学習画像、正解クラスを取得します。

    #f.close()

    # 学習済み重みとネットワークの読み込み
    """
    model =  EfficientNetB4(weights='imagenet',#Imagenetで学習した重みデータ
                            include_top=True,
                            input_shape=None
                       )

    model.compile(loss='categorical_crossentropy',#ネットワークの最適化処理です。
                  optimizer='SGD',
                  metrics=['accuracy'])
    """
    #model = keras.models.model_from_json(open('../learning_directory/results/mvtec_EfficientNetB0_224_Epoch400_Image15adam.json').read())#EfficientNetB0のネットワーク構造を取得します。
    #model.load_weights('../learning_directory/results/mvtec_EfficientNetB0_224_Epoch400_Image15adam.h5')#EfficientNetB0の重み情報をセットします。
    #contamination_l = [0.46,0.47,0.48,0.49]
    ##関数部分
    """
    #スラックにメッセージを送ります。
    def slack_message(text):
        try:
            requests.post(url=webhook_url,
                        data = json.dumps({
                            "text": text
                        }),
                        timeout=(10.0,10.0));
        except requests.exceptions.ConnectTimeout:
            return
    """
    """
    #正常データと異常データを取得し、返します。
    def load_seijou_data():
        #正常データの取得
        path = "../ALL_NORMAL_IMAGES/"
        seijou = []
        category_name = os.path.basename(os.path.dirname(path))
        data = os.listdir(path)
        for rows in data:
            cnt = 0
            fds = os.listdir(path + rows)
            for row in fds:
                images = (path + rows + "/" + row)
                img = img_to_array(load_img(images, target_size=(224,224)))
                seijou.append(img)
                cnt += 1
        seijou = np.asarray(seijou)
        seijou = seijou.astype('float32')
        seijou = seijou / 255.0
        
        return seijou

    #正常データと異常データを取得し、返します。
    def load_ijou_data(_class):
        #異常データの取得
        path = "../datau/sedata/"+str(_class)+"/Test_ijou/"
        ijou = []
        category_name = os.path.basename(os.path.dirname(path))
        data = os.listdir(path)
        for rows in data:
            cnt = 0
            fds = os.listdir(path + rows)
            for row in fds:
                images = (path + rows + "/" + row)
                img = img_to_array(load_img(images, target_size=(224,224)))
                ijou.append(img)
                cnt += 1
        ijou = np.asarray(ijou)
        ijou = ijou.astype('float32')
        ijou = ijou / 255.0
        return ijou
        
    """
    def load_train_data(class_name, size):
        # 正常データ取得
        path = "/home/tomomaya/visa/visa_dataset/" + str(class_name) + "/train/normal/pict"
        train = []
        data = os.listdir(path)
    
        for rows in data:
            row_path = os.path.join(path, rows)
        
            if os.path.isfile(row_path):  # もし rows が画像ファイルなら
                img = img_to_array(load_img(row_path, target_size=(size, size)))
                train.append(img)
            elif os.path.isdir(row_path):  # もし rows がディレクトリなら
                fds = os.listdir(row_path)
                for row in fds:
                    image_path = os.path.join(row_path, row)
                
                    if os.path.isfile(image_path):  # 画像ファイルのみ対象
                        img = img_to_array(load_img(image_path, target_size=(size, size)))
                        train.append(img)

        # データの前処理
        train = np.asarray(train)
        #train = train.astype('float32')
        train = np.asarray(train).astype('float32')
        train = tf.data.Dataset.from_tensor_slices(train).batch(batch_size)

        return train

    def load_seijou_data(class_name, size):
        # 正常データ取得
        path = "/home/tomomaya/visa/visa_dataset/" + str(class_name) + "/test/normal/pict"
        seijou = []
        data = os.listdir(path)
    
        for row in data:
            row_path = os.path.join(path, row)
        
            if os.path.isfile(row_path):  # もし row が画像ファイルなら
                img = img_to_array(load_img(row_path, target_size=(size, size)))
                seijou.append(img)
            elif os.path.isdir(row_path):  # もし row がディレクトリなら
                fds = os.listdir(row_path)
                for row_img in fds:
                    image_path = os.path.join(row_path, row_img)
                
                    if os.path.isfile(image_path):  # 画像ファイルのみ対象
                        img = img_to_array(load_img(image_path, target_size=(size, size)))
                        seijou.append(img)

        # データの前処理
        seijou = np.asarray(seijou)
        #seijou = seijou.astype('float32')
        #seijou = seijou.batch(batch_size) 
        seijou = np.asarray(seijou).astype('float32')
        seijou = tf.data.Dataset.from_tensor_slices(seijou).batch(batch_size)
        return seijou

    def load_ijou_data(class_name, size):
        # 異常データ取得
        path = "/home/tomomaya/visa/visa_dataset/" + str(class_name) + "/test/anomaly/pict"
        ijou = []
        data = os.listdir(path)
    
        for rows in data:
            row_path = os.path.join(path, rows)
        
            if os.path.isfile(row_path) and rows != "good":  # もし rows が画像ファイルで、"good" でない場合
                img = img_to_array(load_img(row_path, target_size=(size, size)))
                ijou.append(img)
            elif os.path.isdir(row_path):  # もし rows がディレクトリなら
                fds = os.listdir(row_path)
                for row_img in fds:
                    image_path = os.path.join(row_path, row_img)
                
                    if os.path.isfile(image_path):  # 画像ファイルのみ対象
                        img = img_to_array(load_img(image_path, target_size=(size, size)))
                        ijou.append(img)

        # データの前処理
        ijou = np.asarray(ijou)
        #ijou = ijou.astype('float32')
        #ijou = ijou.batch(batch_size)
        ijou = np.asarray(ijou).astype('float32')
        ijou = tf.data.Dataset.from_tensor_slices(ijou).batch(batch_size) 
        return ijou
    
    def auc_calc(seijou_label,ijou_label,num,name):
        y_true = np.ones(len(seijou_label)+len(ijou_label))
        y_true[:len(seijou_label)] = -1
        #print(len(y_true))
        fpr, tpr, thresholds = metrics.roc_curve(y_true, np.hstack((seijou_label, ijou_label)))
        auc = metrics.auc(fpr, tpr)
        plt.clf()
        plt.plot(fpr, tpr, label=name + '(AUC = %.3f)'%(auc))

        plt.legend()
        plt.title(name + '(ROC)')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.grid(True)
        #plt.savefig(path+"/"+name+str(num)+".png")
        
        return auc

    #AIモデルの出力を、中間層に変えて返します。
    def model_modify(model, layer):
        print(model.layers[layer].name) # 中間層の名前を出力
        model = Model(inputs=model.input,outputs=model.layers[layer].output)
        
        return model

    #最短距離削減でプロット数を削減する準備です。(to:reduce_plot)
    def daiki_check():
        

        neighbor = 3
        contamination_l = [0.1]
        #size=224#resnet50 effiB0
        #size=240 #effiB1
        size=224 #effiB4
                    
        #削減処理
        #'''
        #dname="EfficientNetB0"
        dname="ResNet50"
        path = './'+dname+'layer_LOG/'+str(neighbor)+'_neigh/Log/'
        if not os.path.exists(path):
            os.makedirs(path,exist_ok=True)

                                    
        #class_list = ["color","cut","hole","metal_contamination","thread"]#cerpet
        #class_list = ["hole"]#cerpet
        #"carpet","tile","leather","wood","grid","bottle","cable","metal_nut","capsule","hazelnut","pill","screw","toothbrush","transistor","zipper"
        #mv_list=["carpet","grid","bottle","screw"]
        mv_list= [
        "candle_trim", "capsules_trim", "cashew_trim", "chewinggum_trim", "fryum_trim",
        "macaroni1_trim", "macaroni2_trim", "pcb1_trim", "pcb2_trim", "pcb3_trim", "pcb4_trim", "pipe_fryum_trim"]


            
        for contamination in contamination_l:

            for classname in mv_list:
                slack_message(classname)
                slack_message("層の調査")
                seijou = load_seijou_data(classname,size)
                #LOF学習データ読み込み
                #f=np.load("../REDUCE_PLOT/results/"+classname+"_plot.npz")#プロットデータの画像が入っています。
                #c_train,c_label=f['SP_data'],f['SP_label']#プロットデータの学習画像、正解クラスを取得します。
                c_train=load_train_data(classname,size)#通常通りに訓練画像を読み込む
                #c_train=load_train_data_generate(classname)#訓練画像の枚数を増やす(grit用)
                ijou=load_ijou_data(classname,size)
                #clf,C_train = get_train(model, c_train,neighbor,contamination)
                #gravity = calc_gravity(C_train)
                #model = model_modify(model1, layer)
                with open(path+"all_"+classname + str(contamination)+'.csv','w') as log:

                    #ijou,ijou2,ijou3,ijou4,ijou5=ijou_define(classname,log)
                    log.write("layer")
                    log.write(",")
                    log.write("seijou")
                    log.write(",")
                    log.write("ijou")
                    log.write(",")
                    log.write("auc")
                    log.write(",\n")


                    reduce_plot(c_train,neighbor,contamination,seijou,ijou,log,classname,dname, size)#最短距離手法でプロット削減、推論
            #slack_message(_class)
            slack_message("クラス終了!")


    #プロット点の重心を計算します
    def calc_gravity(train):
        #重心計算部分
        gravity = np.zeros(len(train[0]),dtype=float)#重心
        g_sum = 0#tmp
        for d in range(len(train[0])):#特徴量の次元数回
            for i in range(len(train)):#全プロット回
                g_sum += train[i,d]
            #print(g_sum,len(train))
            gravity[d] = g_sum/len(train)
            g_sum=0
        return gravity

    #最短距離削減でプロット点を削減します(from:daiki_check)
    #def reduce_plot(model,clf,train,layer,neigh,cont,scaler,seijou,ijou,wood_gravity,tile_gravity,
    #                       carpet_gravity,leather_gravity,grid_gravity,log,classname):
    def reduce_plot(train,neigh,cont,seijou,ijou,log,classname,dname, size):

        count = 0
        tmp=0#確認用
        seijou_l=[]
        ijou_l=[]
        layer = []
        #B4 all478 block3 89-147
        #B1 343
        #B0 241
        #resnet 177
        
        i=0
        while(i!=177):
            layer.append(i)
            i=i+1
            
        """
        for i in range(147):
           # if i!=5 and i!=6 and i!=7:
           layer.append(i)

        """
        print(len(layer))
        # model =  ResNet50(weights='ResNet50',#Imagenetで学習した重みデータ
        #                         include_top=True,
        #                         input_shape=None
        #                    )
        model = ResNet50(weights='imagenet', include_top=True, input_shape=(size, size, 3))

        model.compile(loss='categorical_crossentropy',#ネットワークの最適化処理です。
                      optimizer='SGD',
                      metrics=['accuracy'])
        
        for l in layer:
            #try:
                print(classname)
                print(len(train))
                print("layer",l)
                model1 = model_modify(model, l)
                #try:
                clf = get_train(model1, train,neigh,cont)
                #except:
                #    print("エラー")

                log.write(str(l))#プロット数の記録
                log.write(",")
                acc,cnt,seijou_l = get_score(model1,clf,seijou)
                log.write(str(int(acc/cnt*100)))#正常データの正解率の記録
                log.write(",")
                acc,cnt,ijou_l = get_score(model1,clf,ijou)
                log.write(str(100-int(acc/cnt*100)))#異常データの正解率の記録
                log.write(",")
                #log.write(",\n")  
                #path2 = './'+dname+'Reduce_LOG/layer_'+str(l)+'/'+str(neigh)+'_neigh/AUC/'+str(cont)
                #print(path)
                #if not os.path.exists(path2):
                #    os.makedirs(path2,exist_ok=True)
                auc=auc_calc(seijou_l,ijou_l,len(train),classname)#seijou,ijou,num,path,name
                log.write(str(round(auc,3)))
                log.write(",\n")
                del clf
                del model1
                del acc,cnt,auc
            #except:
             #   print("エラー")
               

    #LOFの学習を行います
    def get_train(model, X_train,neigh,cont):
        print("Fitting...")
        train = model.predict(X_train)#学習データのネットワーク中間出力を取得する
        print(train.shape)
        train = train.reshape((len(train),-1))#データを整形する
        #ms = MinMaxScaler()#正規化オブジェクトを作成します。
        #ms = ms.fit(train)#学習データで正規化オブジェクトの正規化式を作成します。
        #train = ms.transform(train)#学習データを正規化する。
        

        clf = LocalOutlierFactor(n_neighbors=neigh, novelty=True, contamination=cont)#LOFのオブジェクトを作成する
        clf.fit(train)#LOFを学習データで学習する
        return clf

    #LOFの推論を行い、正常、異常判定を行います。
    def get_score(model, clf, X_test):
        test_normal = model.predict(X_test)#テストデータのネットワーク中間出力を取得します
        test_normal = test_normal.reshape((len(test_normal),-1))#データ整形します
        #test_normal = scaler.transform(test_normal)#学習データで学習した正規化オブジェクトで、テストデータを正規化します。
        
        print("Prediction...")
        label=-clf.decision_function(test_normal)
        prediction = clf.predict(test_normal)#LOFの推論です。1==正常、-1==異常
        cnt = 0
        acc = 0
        #正常と判断された数をカウントします
        for i in prediction:
            if i == 1:
                acc += 1
            cnt += 1
        print("Acc : " + str(acc) + " / " + str(cnt) + " (" + str(int(acc/cnt*100)) + "%)")#正常と判断された数で%表示します。(正常データ:100が最も良い　異常データ:0が最も良い)
        return acc,cnt,label


    def get_lof_all_class(model,train):
        setting_contami=1
        if(setting_contami==1):#閾値をあるcontamiで固定したい場合、有効
            c = 0.35#contaminationの値
            clf,scaler,waste = get_train(model,train,3,0.49)
            fit_offset = clf.offset_#(*1)　_　閾値をあるcontamiで固定する場合
            train_size = len(train)-100
            #クラス画像のロード
            seijou = load_seijou_data()
            #保存先ファイルを開く
            L_path = './Reduce_LOG/layer_166/3_neigh/Log'
            with open(L_path+'/seijou_allcontami.csv','w') as log:
                #lofオブジェクトのロード
                P_path = './Reduce_LOG/layer_166/3_neigh/Pickle/0.1'
                while train_size>100:#全オブジェクトファイル回
                    with open(P_path+'/LOF_Plot_'+str(train_size),'rb') as file:
                        clf = pickle.load(file)
                    #lofのスコア推論
                    clf.offset_ = fit_offset#(*1)
                    acc,cnt = get_score(model,clf,seijou,scaler)
                    #結果を書き込み
                    log.write(str(train_size))#プロット数の記録
                    log.write(",")
                    log.write(str(int(acc/cnt*100)))#異常データの正解率の記録
                    log.write(",\n")
                    train_size-=100
        else:#閾値は最大プロット数の時で固定する場合
            #正規化オブジェクトの作成
            train = model.predict(train)#学習データのネットワーク中間出力を取得する
            train = train.reshape((len(train),-1))#データを整形する
            scaler = MinMaxScaler()#正規化オブジェクトを作成します。
            scaler = scaler.fit(train)#学習データで正規化オブジェクトの正規化式を作成します。
    
        
        #class_list = ['fox_tail','brown_leaf','cap_screw','wrapping']
        class_list = []
        for _class in class_list:
            train_size = len(train)-100
            #クラス画像のロード
            ijou = load_ijou_data(_class)#選択したクラスの異常データをロード
            #保存先ファイルを開く
            L_path = './Reduce_LOG/layer_166/3_neigh/Log'
            with open(L_path+'/'+str(_class)+'_allcontami.csv','w') as log:
                #lofオブジェクトのロード
                P_path = './Reduce_LOG/layer_166/3_neigh/Pickle/0.1'
                while train_size>100:#全オブジェクトファイル回
                    with open(P_path+'/LOF_Plot_'+str(train_size),'rb') as file:
                        clf = pickle.load(file)
                    clf.offset_ = fit_offset#(*1)
                    #lofのスコア推論
                    acc,cnt = get_score(model,clf,ijou,scaler)
                    #結果を書き込み
                    log.write(str(train_size))#プロット数の記録
                    log.write(",")
                    acc,cnt = get_score(model,clf,ijou,scaler)
                    log.write(str(int(acc/cnt*100)))#異常データの正解率の記録
                    log.write(",\n")
                    train_size-=100


    '''def test(model,train,layer):
        #テスト正常データのロード
        seijou = load_seijou_data()
        ijou_b = load_ijou_data('brown_leaf')
        ijou_f = load_ijou_data('fox_tail')
        ijou_c = load_ijou_data('cap_screw')
        ijou_w = load_ijou_data('wrapping')
        #LOFの作成
        neighbor = 3
        cont_list = [0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.45]
        with open('./results/contamination_list.csv','w') as log:
            log.write(",Seijou,brown_leaf,fox_tail,cap_screw,wrapping,\n")
            for contamination in cont_list:
                log.write(str(contamination))
                log.write(",")
                clf,scaler,X_train = get_train(model,train,neighbor,contamination)
                acc,cnt = get_score(model, clf, seijou,scaler)
                log.write(str(int(acc/cnt*100)))
                log.write(",")
                acc,cnt = get_score(model, clf, ijou_b,scaler)
                log.write(str(int(acc/cnt*100)))
                log.write(",")
                acc,cnt = get_score(model, clf, ijou_f,scaler)
                log.write(str(int(acc/cnt*100)))
                log.write(",")
                acc,cnt = get_score(model, clf, ijou_c,scaler)
                log.write(str(int(acc/cnt*100)))
                log.write(",")
                acc,cnt = get_score(model, clf, ijou_w,scaler)
                log.write(str(int(acc/cnt*100)))
                log.write(",\n")
    '''

    #contaminationの変化による閾値の推移を確認する。
    def check_bunsan_ikiti(model, X_train, layer):
        
        X_train_LOG = X_train
        with open('./Syuron_tuika/contamination_list.csv','w') as log:
            log.write("contamination,Score,\n")
            contamination_list=np.arange(0.01,0.50,0.01)
            neighbor = 3
            for contamination in contamination_list:
                X_train = X_train_LOG
                clf,scaler,X_train = get_train(model, X_train,neighbor,contamination)
                log.write(str(contamination))
                log.write(",")
                log.write(str(clf.offset_))
                log.write(",\n")
                
        
    def slack_message(text):
        try:
            requests.post(url=webhook_url,
                        data = json.dumps({
                            "text": text
                        }),
                        timeout=(10.0,10.0));
        except requests.exceptions.ConnectTimeout:
            return

    #実制御部分
    slack_message("プロット削減(最短距離削減)を行います")
    #layer = 141#resnet50 3blockの最後から二番目の層　総合大会用141層

    #model1 = model_modify(model, layer)
    #layer=[166]
    daiki_check()#layer調査ver
    #check_bunsan_ikiti(model1,X_train,layer)#contaminationでの閾値の推移を確認
    #get_lof_all_class(model1,X_train)
    #test(model1,X_train,layer)
    slack_message("プログラム終了!お疲れ様!")

    """
    test_train = [1,2,3,4,10,11,12,13,14,15,70,100,120,125]
    reduce_scatter_plot(model1,test_train)
    """
except:
    slack_message("エラーが発生しました。:"+traceback.format_exc())
