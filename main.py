import tensorflow as tf
from tensorflow.keras.models import load_model
import glob
import math
import numpy as np
import matplotlib.pyplot as plt
import json
import os


import applyImageType as imgtype



#===========================================================================================================
def change2png(folder_of_images):
    imageList = []
    #for ext in ["jpg", "jpeg", "png", "bmp", "tif"]:
    for ext in ["jpg", "jpeg", "bmp", "tif"]:
        imageList.extend(glob.glob(f"{folder_of_images}/*.{ext}"))

    for i, inp_path in enumerate(imageList):
        print(inp_path)
        # Extract the filename from the input path
        filename, extension = os.path.splitext(os.path.basename(inp_path))
        img_out_path = folder_of_images + '/' + filename + '.png'

        if extension.lower() == ".tif":
            image = cv2.imread(inp_path, cv2.IMREAD_UNCHANGED)
            cv2.imwrite(img_out_path, image)
            os.remove(inp_path)  # Delete old file
        else:
            # Read the image using TensorFlow for supported formats
            image = tf.io.read_file(inp_path)
            image = tf.image.decode_image(image)

            # Convert the image to PNG format
            png_image = tf.image.encode_png(image)
            tf.io.write_file(img_out_path, png_image)

            # Delete old file
            tf.io.gfile.remove(inp_path)

def image_resize(img, offset_h, offset_w, model_h, model_w):
    img_h, img_w, img_ch = img.shape
    
    #    if model_h < img_h:
    image_h = math.ceil(img_h/(model_h - offset_h) - 1)*(model_h - offset_h) + model_h
    padding_h = [[img_h - 1, 0], [0, 0], [0, 0]]
    
    for itr in range(20):
        if img_h < image_h:
            img = tf.pad(img, padding_h, "REFLECT")
            img_h, img_w, img_ch = img.shape
    img = tf.image.crop_to_bounding_box(img, img_h - image_h, 0, image_h, img_w)
                
    #    if model_w < img_w:
    image_w = math.ceil(img_w/(model_w - offset_w) - 1)*(model_w - offset_w) + model_w
    padding_w = [[0, 0], [img_w - 1, 0], [0, 0]]
    for itr in range(20):
        if img_w < image_w:
            img = tf.pad(img, padding_w, "REFLECT")
            img_h, img_w, img_ch = img.shape
    img = tf.image.crop_to_bounding_box(img, 0, img_w - image_w, img_h, image_w)

    return img

# image according to model input is splitted to size of model size (return tensor size: batch, hight, width, channel)
def split_image(img, offset_h, offset_w, model_h, model_w):
    img_h, img_w, img_ch = img.shape

    splited_image = []
    if img_h > model_h or img_w > model_w:
        del_w = model_w - offset_w
        del_h = model_h - offset_h

        for step_w in range(0, img_w - del_w, del_w):
            for step_h in range(0, img_h - del_h, del_h):
                #print(step_h, step_w, step_h+model_h, step_w+model_w)
                splited_image.append(tf.image.crop_to_bounding_box(img, step_h, step_w, model_h, model_w))
    else:
        splited_image.append(img)

    return tf.stack(splited_image)

# results are fussed to one image from splitted tensor, return new image with phase map
def sum_splited(img, offset_h, offset_w, model_h, model_w, img_h, img_w, img_ch):
    
    middle = tf.constant(1.0,shape=(model_h-2*offset_h,model_w-2*offset_w,img_ch))
    se_left = tf.stack([tf.range(0.0,offset_w)/(offset_w-1) for i in range(model_h-2*offset_h)],axis=0)
    se_up = tf.stack([tf.range(0.0,offset_w)/(offset_w-1) for i in range(model_w-2*offset_w)],axis=1)
    se_right = tf.stack([(tf.range(offset_w,0.0,-1.)-1.)/(offset_w-1) for i in range(model_h-2*offset_h)],axis=0)
    se_down = tf.stack([(tf.range(offset_w,0.0,-1.)-1.)/(offset_w-1) for i in range(model_w-2*offset_w)],axis=1)

    se_left_st = []
    se_up_st = []
    se_right_st = []
    se_down_st = []

    for i in range(img_ch):
        se_left_st.append(se_left)
        se_up_st.append(se_up)
        se_right_st.append(se_right)
        se_down_st.append(se_down)

    se_left = tf.stack(se_left_st,axis=2)
    se_up = tf.stack(se_up_st,axis=2)
    se_right = tf.stack(se_right_st,axis=2)
    se_down = tf.stack(se_down_st,axis=2)

    s_wall_h = tf.constant(1.0,shape=(offset_h,model_w-2*offset_w,img_ch))
    s_wall_w = tf.constant(1.0,shape=(model_h-2*offset_h,offset_w,img_ch))
    s_edge = tf.constant(1.0,shape=(offset_h,offset_w,img_ch))
    
    result_img = np.zeros((img_h, img_w, img_ch))
    i = 0

    del_w = model_w - offset_w
    del_h = model_h - offset_h
    
    for step_w in range(0, img_w - del_w, del_w):
        for step_h in range(0, img_h - del_h, del_h):

            s_left_up = tf.identity(s_edge)
            s_right_up = tf.identity(s_edge)
            s_right_down = tf.identity(s_edge)
            s_left_down = tf.identity(s_edge)
            
            s_left = tf.identity(s_wall_w)
            s_right = tf.identity(s_wall_w)
            s_up = tf.identity(s_wall_h)
            s_down = tf.identity(s_wall_h)
            
            if step_w != 0:
                s_left_up = s_left_up * se_left[:offset_h,:offset_w]
                s_left_down = s_left_down * se_left[:offset_h,:offset_w]
                s_left = s_left * se_left 
                
            if step_h != 0:
                s_left_up = s_left_up * se_up[:offset_h,:offset_w]
                s_right_up = s_right_up * se_up[:offset_h,:offset_w]
                s_up = s_up * se_up
                
            if step_w != img_w - model_w:
                s_right_up = s_right_up * se_right[:offset_h,:offset_w]
                s_right_down = s_right_down * se_right[:offset_h,:offset_w]
                s_right = s_right * se_right
            
            if step_h != img_h - model_h:
                s_left_down = s_left_down * se_down[:offset_h,:offset_w]
                s_right_down = s_right_down * se_down[:offset_h,:offset_w]
                s_down = s_down * se_down
        
            up_mask = tf.concat([s_left_up,s_up,s_right_up],1)
            midle_mask = tf.concat([s_left,middle,s_right],1)
            down_mask = tf.concat([s_left_down,s_down,s_right_down],1)
            img_mask = tf.concat([up_mask,midle_mask,down_mask],0)
            
            hs = step_h
            he = step_h + model_h

            ws = step_w
            we = step_w + model_w
            
            result_img[hs:he, ws:we] = result_img[hs:he, ws:we] + img[i] * img_mask
            i = i + 1
    
    return result_img


def find_mag(img, find_mag_bar, find_mag_unit):
    
    um_classes = np.array([0, 1, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000], dtype=np.float32)
    
    config = find_mag_unit.get_config()
    batch, model_h_mag, model_w_mag, CHANNELS = config["layers"][0]["config"]["batch_input_shape"]
    print("input shape for magnification detection: ", batch, model_h_mag, model_w_mag, CHANNELS)
    
    img_h, img_w, cha = img.shape
    
    if img_h - model_h_mag < 0:
        padding = [[model_h_mag - img_h, 0],[0, 0],[ 0, 0]]
        img = tf.pad(img, padding, mode='Constant', constant_values = 1.0)
    if img_w - model_w_mag < 0:
        padding = [[0, 0],[model_w_mag - img_w, 0],[ 0, 0]]
        img = tf.pad(img, padding, mode='Constant', constant_values = 1.0)

    img_h, img_w, cha = img.shape

    if img_h > model_h_mag or img_w > model_w_mag:
        img = tf.image.crop_to_bounding_box(img, img_h - model_h_mag, img_w - model_w_mag, model_h_mag, model_w_mag)
    
    croped_img = tf.expand_dims(tf.image.rgb_to_grayscale(img), axis=0)
    croped_img = tf.multiply(croped_img, 2.0) - 1
    
    mag_bar = tf.math.round(find_mag_bar.predict(croped_img, use_multiprocessing=True, batch_size=2))
    units_pix_len = tf.math.reduce_sum(mag_bar)
    units_pix_len = units_pix_len.numpy()

    units = find_mag_unit.predict(croped_img, use_multiprocessing=True, batch_size=2)[0]
    units_ID = np.argmax(units)
    
    um_class = um_classes[units_ID]
    
    if units_pix_len > 0. and units_ID > 0.  and um_class > 0.3:
        return units_pix_len / um_class, units_ID
    else:
        return 4., units_ID

def predict_images(folder_of_models, folder_of_images, imagenew_folder, predict_folder, model_version, mag_model_folder, img_mag, thresh, pred_RGB_2plot=False):
        
    #-------------------- params        
    offset_h = 50
    offset_w = 50
    
    #-------------------- change the images to png format
    print('-'*33, ' change2png')
    change2png(folder_of_images)
    
    #-------------------- define path
    images_path = folder_of_images + "/*.png"
    config_path = folder_of_models + "/metadata.json"
    
    #-------------------- Read the JSON config file
    with open(config_path, "r") as f:
        config = json.load(f)
        
    
        
    #-------------------- create image_list
    image_list = glob.glob(images_path)
    
    #-------------------- load magnification model or update mag list
    class CustomModel(tf.keras.Model):
        def empty(self):
            return 0
    # loading of magnification (reading of um numbers)
    find_mag_bar = tf.keras.models.load_model(mag_model_folder+'/line_s.h5',custom_objects={"CustomModel": CustomModel}, compile=False)
    # loading of magnification (reading of merurment bar length)
    find_mag_unit = tf.keras.models.load_model(mag_model_folder+'/number_s.h5',custom_objects={"CustomModel": CustomModel}, compile=False)
    
    #--------------------
    for idx, image_path in enumerate(image_list):
        
        print('-'*11, idx+1, 'of', len(image_list))
        print('large image name: ', image_path)
        
        #-------------------- read image
        img_0 = tf.io.read_file(image_path)
        img_0 = tf.image.decode_png(img_0,3)
        img_0 = tf.image.convert_image_dtype(img_0, tf.float32)
        
        #-------------------- determine image magnification
        if img_mag==None:
            image_mag, _ = find_mag(img_0, find_mag_bar, find_mag_unit)
        else:
            image_mag = img_mag
        print('image magnification: ', image_mag)
        
        #-------------------- select the best model from the JSON file
        selected_model = None
        for file_info in config["files"]:
            mag_low, mag_high = file_info["magnitude"]
            if mag_low < image_mag <= mag_high:
                selected_model = file_info
                break
        if selected_model is None:
            print('There is no compatible model for this magnification:', image_mag)
            continue
        
        #-------------------- Extract parameters from the selected model
        model_name     = selected_model['name']
        preprocessing  = selected_model["preprocessing"] 
        postprocessing = selected_model["postprocessing"] 
        magnitude      = selected_model["magnitude"]           
        detection      = selected_model["detection"]
        sensitivity    = selected_model["sensitivity"]
        opening_pix    = selected_model["opening_pix"]
        closing_pix    = selected_model["closing_pix"]
        
        print("Selected model info:", selected_model)
        print()

        #-------------------- load model
        model_path  = folder_of_models + '/' + model_name
        model = load_model(model_path, compile=False)
        model_h, model_w =  model.input_shape[1:3]  # (height, width)
        model_output_shape =  model.output_shape
        
        #-------------------- preprocessing according to model training
        # define inp_type. becase my code and krego is different
        if preprocessing == 'RGB_NEG_TO_POS' or preprocessing == 'RGB':  
            inp_type = 'RGB'
        elif preprocessing == 'MEAN_EDGES':# or #preprocessing == 'BW_EDGES':  
            inp_type = 'MEAN_EDGES'
        elif preprocessing == 'BW':  
            inp_type = 'BW'
        elif preprocessing == 'BW_EDGES':  
            inp_type = 'BW_EDGES'
        else:
            print('There is no correct preprocessing name')
        
        # apply inp_type on input image 
        img_2plot = img_0
        img_0 = imgtype.apply_image_type(img_0, inp_type)
        #img_2plot = img_0
        dim_0 = img_0.shape
        print('original shape: ', dim_0)
        
        #-------------------- resize for splitting
        
        # resize kone bara behtar kardane prediction
        
        img = image_resize(img_0, offset_h, offset_w, model_h, model_w) 
        dim_s = img.shape
        print('resized shape for splitting: ', dim_s)
        
        #-------------------- split image
        img = split_image(img, offset_h, offset_w, model_h, model_w)
        print('splitted shape: ', img.shape, ' with ', 'offset_h =', offset_h, ' offset_w =', offset_w)
        
        #-------------------- prediction
        print("🚨 input image stats:", tf.reduce_min(img).numpy(), tf.reduce_max(img).numpy(), img.shape, img.dtype)
        
        batch_size = 2
        prediction = []
        for i in range(0,len(img), batch_size):
            im = img[i:min(i+batch_size,len(img))]
            
            prediction_0 = model.predict(im)
            prediction_1 = tf.image.flip_left_right(model.predict(tf.image.flip_left_right(im)))
            prediction_2 = tf.image.flip_up_down(model.predict(tf.image.flip_up_down(im)))
            prediction_3 = tf.image.flip_up_down(tf.image.flip_left_right(model.predict(tf.image.flip_up_down(tf.image.flip_left_right(im)))))
            
            #predd = prediction_0 * prediction_1 * prediction_2 * prediction_3
            predd = (prediction_0 + prediction_1 + prediction_2 + prediction_3)/4
            
            prediction.append(predd)

        prediction   = tf.concat(prediction, axis = 0)
        prediction_s = sum_splited(prediction, offset_h, offset_w, model_h, model_w, dim_s[0], dim_s[1], model_output_shape[-1])#[-dim_0[0]:,-dim_0[1]:]
        prediction_s = prediction_s[-dim_0[0]:,-dim_0[1]:]
        
        # resize kone be size aval iani dim_0
        
        #-------------------- postprocessing on prediction
        # define tar_type. becase my code and krego is different 
        if postprocessing == 'maskR':  
            tar_type = 'maskR'
        elif postprocessing == 'maskORG':  
            tar_type = 'maskORG'
        elif postprocessing == 'maskB':  
            tar_type = 'maskB'
        elif postprocessing == 'ORGB':  
            tar_type = 'ORGB'
        else:
            print('There is no correct postprocessing name')
        
        # apply tar_type on prediction
        if tar_type == 'maskORG':
            prediction_s = (prediction_s + 1.0) / 2.0  # normalize from [-1, +1] to [0, 1]
            prediction_s = tf.cast(prediction_s,tf.float32)
            #if pred_RGB_2plot:
            pred_2plot = prediction_s
            prediction_s = tf.image.rgb_to_grayscale(prediction_s)  # shape: (H, W, 1)
        if tar_type == 'ORGB':
            prediction_s = (prediction_s + 1.0) / 2.0  # normalize from [-1, +1] to [0, 1]
            prediction_s = tf.cast(prediction_s,tf.float32)
            #if pred_RGB_2plot:
            pred_2plot = prediction_s[:,:,:3]
            prediction_s = prediction_s[:,:,3:]  # shape: (H, W, 1)
        elif tar_type == 'maskB':
            pred_RGB_2plot = False
            pred_2plot = prediction_s
            prediction_s = prediction_s[:,:,:1]  # shape: (H, W, 1)           :,:,1:2
        else:
            print('There is no correct tar_type')
                
        #-------------------- apply threshold
        # define threshold 
        if thresh==None:
            threshold = sensitivity
        else:
            threshold = thresh
        print('prediction threshold: ', threshold)
        
        prediction_s = tf.where(prediction_s < threshold, 0.0, 1.0)  # threshold at 0.1
        prediction_s = tf.cast(prediction_s,tf.float32)
    
        #-------------------- resize to original 
        prediction_s = tf.image.resize(prediction_s, dim_0[:2])
        print('resized prediction shape', prediction_s.shape)
        
        if not pred_RGB_2plot:
            pred_2plot = prediction_s
    
        #-------------------- plot
        plt.figure(figsize=(45,45))
        
        plt.subplot(1, 2, 1)
        plt.imshow(img_2plot, aspect=1.0, cmap="gray")
        plt.axis('off')
        
        plt.subplot(1, 2, 2)
        if pred_RGB_2plot:
            plt.imshow(pred_2plot)
        else:
            plt.imshow(pred_2plot[:,:,:1],aspect=1.0, cmap="gray",interpolation='nearest')
        plt.axis('off')
        
        plt.show()
    
        #-------------------- write prediction to file
        # Convert the prediction_s tensor to uint8 before saving
        prediction_s_uint8 = tf.cast(prediction_s[:,:,:1] * 255, tf.uint8)                        # save as binary
        #prediction_s_uint8 = tf.cast(tf.image.grayscale_to_rgb(prediction_s) * 255, tf.uint8)    # save as RGB

        # Encode the image as PNG and write to file
        png_content = tf.io.encode_png(prediction_s_uint8)
        
        predict_path = image_path.replace(imagenew_folder, predict_folder+model_version)
        
        tf.io.write_file(predict_path, png_content)

def write_red_masks_on_images(folder_of_images, imagenew_folder, predict_folder, maskR_new_folder, model_version, mask_invert):
    
    #-------------------- parameters
    red_color = tf.constant([255, 0, 0], dtype=tf.uint8)
    
    #-------------------- define images_path
    #images_path = folder_of_images + "/*.png"
    #images_path = folder_of_images + "/*.jpg"
    
    #-------------------- create image_list
    image_list = glob.glob(folder_of_images + "/*.png") + glob.glob(folder_of_images + "/*.jpg")
    
    #--------------------
    for idx, image_path in enumerate(image_list):
        
        print('-'*11, idx+1, 'of', len(image_list))
        print('image name: ', image_path)
        
        #-------------------- define path
        mask_path  = image_path.replace(imagenew_folder, predict_folder+model_version)
        maskR_path = mask_path.replace(predict_folder, maskR_new_folder)
        
        #-------------------- read image and mask
        image = tf.io.read_file(image_path)
        image = tf.image.decode_png(image,3)
        
        mask = tf.io.read_file(mask_path)
        mask = tf.image.decode_png(mask, channels=1)

        mask = tf.cast(mask, tf.bool)
    
        #-------------------- Convert image to grayscale
        #image = tf.image.rgb_to_grayscale(image)
        #image = tf.image.grayscale_to_rgb(image)  # Convert back to 3 channels
        
        #-------------------- invert mask
        if mask_invert:
            mask = tf.math.logical_not(mask)
        
        #-------------------- Apply the red color to the image where the mask is True
        maskR = tf.where(mask, red_color, image)
        
        #-------------------- Save the result as an image
        maskR = tf.image.encode_png(maskR)
        tf.io.write_file(maskR_path, maskR)



def overlay_two_model_masks(folder_of_images,
                            imagenew_folder,
                            predict_folder,
                            model_version_area,
                            model_version_boundary,
                            output_overlay_folder):

    red_color = tf.constant([255, 0, 0], dtype=tf.uint8)

    image_list = glob.glob(folder_of_images + "/*.png") + glob.glob(folder_of_images + "/*.jpg")

    for idx, image_path in enumerate(image_list):

        print('-'*11, idx+1, 'of', len(image_list))
        print('overlay image:', image_path)

        # ---- paths
        mask_area_path = image_path.replace(imagenew_folder, predict_folder + model_version_area)
        mask_bound_path = image_path.replace(imagenew_folder, predict_folder + model_version_boundary)
        overlay_path = image_path.replace(imagenew_folder, output_overlay_folder)

        # ---- read original image
        image = tf.io.read_file(image_path)
        image = tf.image.decode_png(image, 3)

        # ---- read masks
        mask_area = tf.io.read_file(mask_area_path)
        mask_area = tf.image.decode_png(mask_area, channels=1)
        mask_area = tf.cast(mask_area > 0, tf.bool)

        mask_bound = tf.io.read_file(mask_bound_path)
        mask_bound = tf.image.decode_png(mask_bound, channels=1)
        mask_bound = tf.cast(mask_bound > 0, tf.bool)

        # ---- convert area mask to light blue visualization
        blue_color = tf.constant([0, 200, 255], dtype=tf.uint8)
# ---- get boundary of AREA mask
        area_boundary = extract_mask_boundary(mask_area)

# ---- show ONLY boundary in blue (instead of full area)
        blue_color = tf.constant([0, 200, 255], dtype=tf.uint8)
        image_with_area_boundary = tf.where(area_boundary, blue_color, image)

# ---- overlay RED grain boundaries from boundary model
        final_overlay = tf.where(mask_bound, red_color, image_with_area_boundary)

        
        import matplotlib.pyplot as plt

        plt.figure(figsize=(8,8))
        plt.imshow(final_overlay)
        plt.title("Overlay Result")
        plt.axis("off")
        plt.show()


        # ---- save
        final_overlay = tf.image.encode_png(final_overlay)
        tf.io.write_file(overlay_path, final_overlay)


main_folder     = r"/workspace/notebooks/shashank_data/SERVER_training/projects"
model_folder    = '/3_model'
imagenew_folder = '/4_image_new'
predict_folder  = '/5_predict'

project_name = '/training_GRAIN'

thresh  = 0.3
img_mag = None

ds_2pred = '/Test_Borbet'   # ← EXACT test dataset location

folder_of_images = main_folder + project_name + imagenew_folder + ds_2pred
mag_model_folder = main_folder + '/detect_magnification'



model_version_area = '/20260205_Borbet_area_RGB3'

folder_of_models = main_folder + project_name + model_folder + model_version_area

print('Running AREA model:', model_version_area)

predict_images(folder_of_models, folder_of_images,
               imagenew_folder, predict_folder,
               model_version_area, mag_model_folder,
               img_mag, thresh)




model_version_boundary = '/GRAIN20251103_BORBET'

folder_of_models = main_folder + project_name + model_folder + model_version_boundary

print('Running BOUNDARY model:', model_version_boundary)

predict_images(folder_of_models, folder_of_images,
               imagenew_folder, predict_folder,
               model_version_boundary, mag_model_folder,
               img_mag, thresh)



output_overlay_folder = predict_folder + '/OVERLAY'

overlay_two_model_masks(folder_of_images,
                        imagenew_folder,
                        predict_folder,
                        model_version_area,
                        model_version_boundary,
                        output_overlay_folder)
