#!/usr/bin/env python
# coding: utf-8

# In[226]:


import librosa
import librosa.display
import IPython.display as ipd
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
from scipy.spatial import distance
import numpy as np
from scipy.interpolate import interp1d
from dtaidistance import dtw
from scipy.stats import pearsonr
import pandas as pd


# In[227]:


# add the audio files for teachers and student

sr= 22050
teacheraudio_88 = "Audio/88 bpm 1 Teacher.m4a"
studentaudio_88 = "Audio/88 bpm 1 Teacher.m4a"
studentaudio_88_2 =  "Audio/88 3.wav"


# In[228]:


ipd.Audio(teacheraudio_88)


# In[229]:


ipd.Audio(studentaudio_88)


# In[230]:


ipd.Audio(studentaudio_88_2)


# In[231]:


# add the audio files for teachers and student
teacheraudio_88 = "Audio/88 bpm 1 Teacher.wav"
studentaudio_88 = "Audio/88 3.wav"
ftudentaudio_2 = "Audio/88 3.wav"
#load the student and teacher files
teach,sr= librosa.load(teacheraudio_88)
student,sr2= librosa.load(studentaudio_88)
student2,sr3= librosa.load(ftudentaudio_2)



len(teach),len(student),student2.size


# single sample duration for signal in seconds
sample_duration_t = 1/sr
sample_duration_s = 1/sr2

# total duration of the entire signal
total_teacher = sample_duration_t * len(teach)
total_student = sample_duration_s * len(student)


# display total duration of signal of both teaher and student

print(f"duration of sample is Teacher: {total_teacher:.2f} seconds,Student1: {total_student:.2f} seconds ")



#visualize the waveforms import
import matplotlib.pyplot as plt
plt.figure(figsize=(9,17))

plt.subplot(3, 1, 1)
librosa.display.waveshow(teach, alpha=0.5)
plt.title("Teacher Audio")
plt.ylim(-1, 1)

plt.subplot(3, 1, 2)
librosa.display.waveshow(student,alpha=0.5)
plt.title("Student Audio ")
plt.ylim(-1, 1)

plt.subplot(3, 1, 3)
librosa.display.waveshow(student2,alpha=0.5)
plt.title("Student Audio 88")
plt.ylim(-1, 1)

plt.show()




# Extract tempo and beat frames from the audio file
tempo1, beat_frames1 = librosa.beat.beat_track(y=teach, sr=sr)
tempo2, beat_frames2 = librosa.beat.beat_track(y=student, sr=sr2)

tempo1,tempo2


beat_frames1.size,beat_frames2.size


# Convert beat frames to time
beat_times1 = librosa.frames_to_time(beat_frames1, sr=sr)
beat_times2 = librosa.frames_to_time(beat_frames2, sr=sr2)


# Plotting the waveform and beats
plt.figure(figsize=(7, 8))

# Audio 1 waveform and beats times
plt.subplot(2, 1, 1)
librosa.display.waveshow(teach, sr=sr, alpha=0.6)
plt.vlines(beat_times1, -1, 1, color='r', alpha=0.75, linestyle='--', label='Beats')
plt.title(f'Audio 1 - Tempo:{tempo1[0]} BPM')
plt.xlabel('Time (s)')
plt.ylabel('Amplitude')
plt.legend()



# Audio 2 waveform and beats times
plt.subplot(2, 1, 2)
librosa.display.waveshow(student, sr=sr2, alpha=0.6)
plt.vlines(beat_times2, -1, 1, color='r', alpha=0.75, linestyle='--', label='Beats')
plt.title(f'Audio 2 - Tempo:{tempo2[0]} BPM')
plt.xlabel('Time (s)')
plt.ylabel('Amplitude')
plt.legend()

plt.tight_layout()
plt.show()

avgtempo_t = np.mean(beat_times1)
avgtempo_s = np.mean(beat_times2)


#print(f" Average teachers beats is {avgtempo_t:.2f} while average Students Beats is {avgtempo_s:.2f}")



# Create a figure and a single subplot for time beat time series  
fig, ax1 = plt.subplots(figsize=(6, 4))

# Plotting the time series
ax1.plot(beat_times1, label='Series A', linestyle='--', color='blue')
ax1.plot(beat_times2, label='Series B', linestyle='--', color='orange')

# Setting the title and legend
ax1.set_xlabel('Beats')
ax1.set_ylabel('Time')
ax1.set_title('Original Beat Time Series ')
ax1.legend()

plt.show()



# calculate the distance and get the similarity score with Dynamic Time Warping
distance, paths = dtw.warping_paths(beat_times1, beat_times2, use_c=False)
best_path = dtw.best_path(paths)
similarity_score = distance / len(best_path)

#similarity_score,distance,best_path

#print(f"Audio 2 Beat Times: {beat_times2.size}")



# Shortest Path Plot (Cost Matrix with the path)
#  only the path is plotted, not the entire cost matrix.
plt.figure(figsize=(30, 15))

ax2 = plt.subplot2grid((2, 2), (0, 1))
ax2.plot(np.array(best_path)[:, 0], np.array(best_path)[:, 1], 'green', marker='o', linestyle='-')
ax2.set_title('Shortest Path (Best Path)')
ax2.set_xlabel('Series A Teacher Audio')
ax2.set_ylabel('Series B Student Audio')
ax2.grid(True)





# check the diffence in time from point to point
len(beat_times1),len(beat_times2), len(best_path)
#np.array(best_path),np.array(best_path)[0][0]

#extract the first elements  and last element the best path array
faulty_segment=[]
first_element=[]
last_element= []
faulty_time=[]
for x in best_path:
    first_element.append(x[0])
    last_element.append(x[1])
    
# sort the faulty element
for y in best_path:
    if first_element.count(y[0]) > 1:
        faulty_segment.append(y[1])
    if last_element.count(y[1]) > 1:
        faulty_segment.append(y[1])
#print(faulty_segment,last_element, best_path ) 





# Point-to-Point Comparison Plot
plt.figure(figsize=(15, 13))
ax3 = plt.subplot2grid((2, 2), (1, 0), colspan=2)
ax3.plot(beat_times1, label='Series A Teachers audio', color='blue', marker='o',linestyle='--')
ax3.plot(beat_times2, label='Series B Student Audio', color='orange', marker='x', linestyle='--')
for a, b in best_path:
    ax3.plot([a, b], [beat_times1[a], beat_times2[b]], color='grey', linestyle='-', linewidth=1, alpha = 0.5)
ax3.set_title('Point-to-Point Comparison After DTW Alignment')
ax3.legend()

plt.tight_layout()
plt.show()




results_df = pd.DataFrame({
    'Metric': ['DTW Similarity for Beats'],
    'Value': [similarity_score]
})

results_df['Description'] = [
    "Lower scores indicate greater similarity between the time series."
]

results_df


print("#-----Audio Tempo and Beat Information---------------#") 
print(" ")
# Print tempo and beats information
print(f"Teacher Audio Tempo: {tempo1[0]} BPM")
print(f"Teacher Audio Beat : {beat_times1.size}")
print(f"Teacher Mean Audio Beat Times: {avgtempo_t:.2f} seconds")

print(f"Student Audio Tempo: {tempo2[0]} BPM")
print(f"Student Audio Beat : {beat_times2.size}")
print(f"Student Mean Audio Beat Times:  {avgtempo_s:.2f} seconds")
print("                                                          ") 
print("#-------------Similarity Score and DTW Information---------------#") 
print(" ")
print(f"Similarity Score for beat times : {similarity_score} ")
print(f"DTW Distance for Audio Alignment: {distance:.2f}")
print(f"Best Path for Audio Alignment: {len(best_path)} BPM")

print("  ") 

print("#-------------Beat error detection Information---------------#") 
print(" ")
# get the faulty segment time from the beattime for the student audio files.
for bt in faulty_segment:
     faulty_time.append(beat_times2[bt])
     print(f" beat syncronization issues detected on segment {bt} at {beat_times2[bt]} seconds")
print("                                                          ") 
print("#-------------Total Error Detected---------------#") 

print("  ") 
print(f" Total Possible Errors Points Detected on Beat = {len(faulty_time)}")

print(" ")



#calculate the amplitude envelope
frame_size=1024
Hop_length = 512

# function here to calculate amplitude envelop
def ampltude_envelop(signal,frame_sizeg, hop_length):
    amplitude_envelop=[]
    for i in range(0,len(signal) , hop_length):
        current_frame_amplitude_env = max(signal[i:i+frame_size])
        amplitude_envelop.append(current_frame_amplitude_env)

    return np.array(amplitude_envelop)

ae_teacher_88=ampltude_envelop(teach,frame_size,Hop_length)
ae_student_88=ampltude_envelop(student,frame_size,Hop_length)
ae_t = len(ae_teacher_88)
ae_s = len(ae_student_88)
(ae_t,ae_s)
avgt = np.mean(ae_teacher_88)
avgs = np.mean(ae_student_88)






#visualize the time Domain amplitude envelop feature
# get the frames for the audio files
t_88_frames = range(0,ae_teacher_88.size)
s_88_frames = range(0,len(ae_student_88))
(t_88_frames,s_88_frames)

#set the time for x axis
t = librosa.frames_to_time(t_88_frames, hop_length= Hop_length)
s = librosa.frames_to_time(s_88_frames, hop_length= Hop_length)

# configure ae graph.

plt.figure(figsize=(9,17))

plt.subplot(3, 1, 1)
librosa.display.waveshow(teach)
plt.plot(t,ae_teacher_88, color='r')
plt.title("Teacher Audio Amplitude Envelop")
plt.ylim(-1, 1)

plt.subplot(3, 1, 2)
librosa.display.waveshow(student)
plt.plot(s,ae_student_88, color='r')
plt.title("Student Audio ")
plt.ylim(-1, 1)

plt.show()




















#convert the amplitude envelope to time 
# Convert beat frames to time

t_88_frames = range(0,ae_teacher_88.size)
s_88_frames = range(0,len(ae_student_88))


ampenv_times_teacher = librosa.frames_to_time(ae_teacher_88, sr=sr)
ampenv_times_student = librosa.frames_to_time(ae_student_88, sr=sr2)

ampenv_times_teacher.size,ampenv_times_student.size,t_88_frames





# calculate the distance and get the similarity score with Dynamic Time Warping
distance_ae, paths_ae = dtw.warping_paths(ampenv_times_teacher, ampenv_times_student, use_c=False)
best_path_ae = dtw.best_path(paths_ae)
similarity_score_ae = distance_ae / len(best_path_ae)






# Create a figure and a single subplot that displays Original time series for both spectrograms

fig, ax1 = plt.subplots(figsize=(17, 7))

# Plotting the time series
ax1.plot(ampenv_times_teacher, label='Teachers Amplitude Envelop', color='blue',alpha=0.5)
ax1.plot(ampenv_times_student, label='Student Amplitude Envelop', linestyle='--', color='orange')

# Setting the title and legend
ax1.set_title('Original Time Series for Amplitude Envelop')
ax1.set_xlabel('Amplitude')
ax1.set_ylabel('Time (s)')
ax1.legend()

plt.show()




# Point-to-Point Comparison Plot fro amplitude time series

plt.figure(figsize=(15, 15))
ax3 = plt.subplot2grid((2, 2), (1, 0), colspan=2)
ax3.plot(ampenv_times_teacher, label='Teachers Amplitude Series ', color='blue', marker='o',linestyle='--')
ax3.plot(ampenv_times_student, label='Students Amplitude Series', color='orange', marker='x', linestyle='--')
for a, b in best_path_ae:
    ax3.plot([a, b], [ampenv_times_teacher[a], ampenv_times_student[b]], color='grey', linestyle='-', linewidth=1, alpha = 0.5)
ax3.set_title('Point-to-Point Comparison After DTW Alignment')
ax3.legend()

plt.tight_layout()
plt.show()








avgamt = np.mean(ampenv_times_teacher)
avgams = np.mean(ampenv_times_student)
avgt = np.mean(ae_teacher_88)
avgs = np.mean(ae_student_88)

print("#-----Amplitude Envelop Information---------------#") 
print(" ") 
print (f"Teachers AE total Frames {ae_teacher_88.size }")
print (f"Students AE total Frames {len(ae_student_88) }")
print(f"Similarity Score for Amllitude Envelope : {similarity_score_ae} ")
print(f"DTW Distance After Audio Alignment: {distance_ae:.2f}")
print(f"Best Path After Audio Alignment: {len(best_path_ae)} BPM")
print(" ") 
print(f"Teacher Mean AE is {avgt:.2f}: decay {avgamt:.4f} seconds")
print(f"Students Mean AE is {avgs:.2f}: decay  {avgams:.4f} seconds")


#avgamt,avgams





# Compute the Short-Time Fourier Transform (STFT)
hop_length= 512
teacher_STFT = librosa.stft(y=teach, hop_length=hop_length)
student_STFT = librosa.stft(y=student, hop_length=hop_length)

# Compute the magnitude of the STFT
teachers_SFTP_mg = librosa.amplitude_to_db(np.abs(teacher_STFT), ref=np.max)
student_SFTP_mg = librosa.amplitude_to_db(np.abs(student_STFT), ref=np.max)

# Convert the STFT frames to time
stft_times_teacher = librosa.frames_to_time(range(teacher_STFT.shape[1]), sr=sr, hop_length=hop_length)
stft_times_student = librosa.frames_to_time(range(student_STFT.shape[1]), sr=sr2, hop_length=hop_length)

stft_times_teacher.size,stft_times_student.size





# Plot the spectrogram for teachers audio with the time axis

plt.figure(figsize=(9, 6))

# Plot the STFT magnitude
librosa.display.specshow(teachers_SFTP_mg, sr=sr, x_axis='time', y_axis='log', hop_length=hop_length)
plt.colorbar(format='%+2.0f dB')
plt.title('Teachers Audio Spectrogram')
plt.xlabel('Time (s)')
plt.ylabel('Frequency (Hz)')

plt.tight_layout()
plt.show()





# Plot the spectrogram for student audio with the time axis

plt.figure(figsize=(9, 6))

# Plot the STFT magnitude
librosa.display.specshow(student_SFTP_mg, sr=sr2, x_axis='time', y_axis='log', hop_length=hop_length)
plt.colorbar(format='%+2.0f dB')
plt.title('Students Audio Spectrogram')
plt.xlabel('Time (s)')
plt.ylabel('Frequency (Hz)')

plt.tight_layout()
plt.show()





# Create a figure and a single subplot that displays Original time series for both spectrograms

fig, ax1 = plt.subplots(figsize=(10, 6))

# Plotting the time series
ax1.plot(stft_times_teacher, label='Series A Teacher Audio', color='blue')
ax1.plot(stft_times_student, label='Series B  Student Audio', linestyle='--', color='orange')

# Setting the title and legend
ax1.set_title('Original Time Series')
ax1.set_xlabel('Frequency (Hz)')
ax1.set_ylabel('Time (s)')
ax1.legend()

plt.show()





# calculate the distance and get the similarity score with Dynamic Time Warping
distance_spec, paths = dtw.warping_paths(stft_times_teacher, stft_times_student, use_c=False)
best_path_stft = dtw.best_path(paths)
similarity_score_freq = distance_spec / len(best_path_stft)


#stft_times_teacher, stft_times_student
avgspect_teacher = np.mean(stft_times_teacher)
avgspect_student = np.mean(stft_times_student)
avgmag_teacher = np.mean(teachers_SFTP_mg)
avgmag_student = np.mean(student_SFTP_mg)
#Mean stft magnitude 

print("#-----Spectrogram Information---------------#") 
print(" ") 
print (f"Teachers spectrogram total Frames {teachers_SFTP_mg.size }")
print (f"Students spectrogram  total Frames {student_SFTP_mg.size }")
print(f"Similarity Score for Sectrograms : {similarity_score_freq} ")
print(f"DTW Distance After Audio Alignment: {distance_spec:.2f}")
print(f"Best Path After Audio Alignment: {len(best_path_stft)} BPM")
print(" ") 
print(f"Teacher Mean Spectral Magnitude is {avgmag_teacher:.2f}: decay {avgspect_teacher:.4f} seconds")
print(f"Students Mean Spectral Magnitude is {avgmag_student:.2f}: decay  {avgspect_student:.4f} seconds")







# Shortest Path Plot (Cost Matrix with the path)
# In this example, only the path is plotted, not the entire cost matrix.
plt.figure(figsize=(30, 15))

ax2 = plt.subplot2grid((2, 2), (0, 1))
ax2.plot(np.array(best_path_stft)[:, 0], np.array(best_path_stft)[:, 1], 'green', marker='o', linestyle='-')
ax2.set_title('Shortest Path (Best Path)')
ax2.set_xlabel('Series A Teahear Audio')
ax2.set_ylabel('Series B Stdent Audo')
ax2.grid(True)


# In[259]:


# Point-to-Point Comparison Plot for the STFT

plt.figure(figsize=(10, 12))
ax3 = plt.subplot2grid((2, 2), (1, 0), colspan=2)
ax3.plot(stft_times_teacher, label='Series A Teachers audio', color='blue', marker='o')
ax3.plot(stft_times_student, label='Series B students Audio', color='orange', marker='x', linestyle='--')
for a, b in best_path_stft:
    ax3.plot([a, b], [stft_times_teacher[a], stft_times_student[b]], color='grey', linestyle='-', linewidth=1, alpha = 0.5)
ax3.set_title('Point-to-Point Comparison After DTW Alignment for STFT')
ax3.set_xlabel('Frequency (Hz)')
ax3.set_ylabel('Time in (s)')
ax3.legend()

plt.tight_layout()
plt.show()


# In[260]:


Similarity_For_Frequency = pd.DataFrame({
    'Metric': ['DTW Similarity Score'],
    'Value': [similarity_score_freq]
})

Similarity_For_Frequency['Description'] = [
    "Lower scores indicate greater similarity between the time series."
]

Similarity_For_Frequency


# In[ ]:




