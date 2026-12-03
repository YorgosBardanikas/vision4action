"""Script to control whether LDA decoding holds when pre-target movement velocity 
is regressed-out of the MUA.
"""

import os
import mne
import pickle
import numpy as np
import xarray as xr
from analysis_scripts import utils
from scipy.signal import savgol_filter
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split


def regress_out_kinematics(mua, hand_vel, train_inds, test_inds, times):
    """
    Fit one regression per channel using training trials and
    the pre-target window (-200 to 0 ms).

    Apply the fitted regression to test trials throughout
    the entire epoch.
    """

    mua_train, mua_test = mua[train_inds], mua[test_inds]
    vel_train, vel_test = hand_vel[train_inds], hand_vel[test_inds]

    pre_inds = np.where((times >= -200) & (times <= 0))[0]

    ntest_trials, nchannels, ntimes = mua_test.shape
    mua_residuals = np.zeros_like(mua_test)

    for ch in range(nchannels):

        # Fit using only pre-target observations
        x_train = vel_train[:, pre_inds].flatten()[:, np.newaxis]
        y_train = mua_train[:, ch, pre_inds].flatten()

        model = LinearRegression().fit(x_train, y_train)

        # Predict kinematics-related MUA throughout the entire epoch
        x_test = vel_test.flatten()[:, np.newaxis]
        y_test = mua_test[:, ch, :]
        vel_predictions = model.predict(x_test).reshape(ntest_trials, ntimes)

        # Remove predicted contribution
        mua_residuals[:, ch, :] = y_test - vel_predictions

    return mua_residuals


# Parameters setting
subj = 'jazz'
onset = 'targ'
content = 'mua'
rgr = 'goal'
nperms = 192
nld = 2
lds = [f'Ax{l+1}' for l in range(nld)]
path = f'{utils.PATH}/LDA_2d/'

### ----- Load all the data -----

# Load the LDA model and the shuffled models
lda_loaded = []
filenames = [f'{subj}-{onset}-{content}_LDA_model_{rgr}.pkl',
             f'{subj}-{onset}-{content}_LDA_model_{rgr}_shuffled.pkl']
for filename in filenames:
    with open(os.path.join(path, filename),'rb') as handle:
        lda_loaded.append(pickle.load(handle))

ldas, lda_models_perms = lda_loaded

# Load the relevant epochs of MUA and behavior
session_type = 'short12J' if subj == 'jazz' else 'short12E'
epochList,epochListBhv = [],[]
for tt in [2,3,4]:
    epochList.append(utils.load_epochs(session_type, onset, tt, content=content))
    epochListBhv.append(utils.load_epochs(session_type, onset, tt, content='bhv'))
epochs = mne.concatenate_epochs(epochList, on_mismatch='ignore')
epochs_bhv = mne.concatenate_epochs(epochListBhv, on_mismatch='ignore')
epochs_bhv, epochs = utils.keep_1attempt_trials(epochs_bhv, epochs)
epochs = epochs.crop(tmin=-0.62, tmax=0.921, include_tmax=False) # crop to align to epochs_bhv

ch_names = epochs.ch_names
times = epochs.times
areas = ['7A','M1']
true_trials = epochs.events[:,2]

# Load the hand velocity to regress out from the MUA
hand_vel = epochs_bhv.get_data(picks=['Hand Velocity']).squeeze()
hand_vel = savgol_filter(hand_vel,101,2)
nepochs = hand_vel.shape[0]

# Select 50% of trials to fit the linear regression and test on the rest 50%
lr_train_inds, lr_test_inds = train_test_split(np.arange(nepochs), 
                                               test_size=0.5, random_state=10, shuffle=True)
true_trials = true_trials[lr_test_inds] # save only test true trials


### ----- Test the LDA models (real and shuffled) -----

# Project new trials and predict movement direction
predictions,projections,predictions_shuf = [],[],[]

for area, lda, lda_perms in zip(areas, ldas, lda_models_perms):

    ch_inds = mne.pick_channels_regexp(ch_names,f'{area}')
    ch_names_ = np.array(ch_names)[ch_inds]
    mua_data = epochs.copy().pick(ch_names_).get_data()

    mua_residuals = regress_out_kinematics(mua_data, hand_vel, 
                                           lr_train_inds, lr_test_inds, times)
    
    mua_residuals = mua_residuals.transpose(0,2,1)
    ntr,nt,nch = mua_residuals.shape
    epochs_lda = mua_residuals.reshape((ntr*nt,nch))

    # Compute predictions of the movement direction from the real LDA model
    predictions.append(lda.predict(epochs_lda).reshape((ntr,nt)))
    # Project new trials on the discriminant axes from the real LDA model
    projections.append(lda.transform(epochs_lda).reshape((ntr,nt,nld)).transpose(2,0,1))

    # Compute predictions of the movement direction from LDA models trained on shuffled directions
    preds = []
    for lda_ in lda_perms:
        preds.append(lda_.predict(epochs_lda).reshape((ntr,nt)))
    predictions_shuf.append(preds)


### ----- Format in xarrays and save -----

# The real predictions and projections
trial_counts = np.arange(true_trials.shape[0])
lda_projections = xr.DataArray(np.array(projections), dims=['areas','PCs','trials','times'],
                                    coords=[areas, lds, trial_counts, times])
lda_predictions = xr.DataArray(np.array(predictions), dims=['areas','trials','times'],
                                                    coords=[areas, trial_counts, times])
lda_predictions = lda_predictions.assign_coords(true_trials=('trials',true_trials))

lda_set = xr.Dataset({'projections':lda_projections, 'predictions':lda_predictions})
filename1 = f'{subj}-{onset}-{content}_LDA_LS{rgr}_resid.nc'
lda_set.to_netcdf(os.path.join(path, filename1), engine='h5netcdf')

# The shuffled predictions
data = np.array(predictions_shuf).astype(np.float32)
lda_predictions_shuf = xr.DataArray(data, dims=['areas','perms','trials','times'],
                        coords=[areas, np.arange(nperms), true_trials, times])

filename2 = f'{subj}-{onset}-{content}_LDA_LS{rgr}_shuffled_resid.nc'
lda_predictions_shuf.to_netcdf(os.path.join(path, filename2), engine='h5netcdf')