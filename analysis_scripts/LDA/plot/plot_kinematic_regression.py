"""Script to plot the results of linear regression between 
the MUA and the hand velocity.
"""

import os
import mne
import pickle
import numpy as np
import matplotlib.pyplot as plt
from analysis_scripts import utils
from scipy.signal import savgol_filter
from sklearn.metrics import r2_score
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split


def plot_kinematic_regression(mua, hand_vel, train_inds, test_inds,
                             times, area, ch_names, n_channels=2):
    """
    Evaluate the relationship between hand velocity and MUA.

    Regression is fitted using training trials and only the
    pre-target window (-200 to 0 ms).

    Diagnostics are computed on held-out test trials.
    """

    pre_inds = np.where((times >= -200) & (times <= 0))[0]

    mua_train = mua[train_inds]
    mua_test = mua[test_inds]

    vel_train = hand_vel[train_inds]
    vel_test = hand_vel[test_inds]

    ntest_trials, nchannels, _ = mua_test.shape

    r2_values = np.zeros(nchannels)
    residuals = np.zeros_like(mua_test)

    diagnostic_data = {}

    for ch in range(nchannels):

        # Fit regression using all pre-target observations
        x_train = vel_train[:, pre_inds].flatten()[:, np.newaxis]
        y_train = mua_train[:, ch, pre_inds].flatten()

        model = LinearRegression().fit(x_train, y_train)

        # Apply regression throughout the entire test epoch
        x_test = vel_test.flatten()[:, np.newaxis]
        predictions = model.predict(x_test).reshape(ntest_trials, -1)

        residuals[:, ch, :] = mua_test[:, ch, :] - predictions

        # Average velocity and MUA within the pre-target window
        x_test_mean = vel_test[:, pre_inds].mean(axis=1)
        y_test_mean = mua_test[:, ch, pre_inds].mean(axis=1)

        # Average predicted MUA within the same window
        predicted_mean = predictions[:, pre_inds].mean(axis=1)

        residual_mean = y_test_mean - predicted_mean

        r2_values[ch] = r2_score(y_test_mean, predicted_mean)

        if ch < n_channels:
            diagnostic_data[ch] = {
                'velocity': x_test_mean,
                'original': y_test_mean,
                'residual': residual_mean,
                'model': model}

    # Plot
    fig, ax = plt.subplots(2, n_channels, figsize=(4*n_channels, 7), constrained_layout=True)

    for i, (ch, data) in enumerate(diagnostic_data.items()):

        x = data['velocity']
        y = data['original']
        residual = data['residual']

        # Original MUA
        x_line = np.linspace(x.min(), x.max(), 100)
        ax[0, i].plot(x_line, model.predict(x_line[:, np.newaxis]),
                        color='black', lw=2)
        ax[0, i].scatter(x, y, s=35, alpha=0.7)
        ax[0, i].set_title(ch_names[ch])
        ax[0, i].set_xlabel('Hand velocity')
        ax[0, i].set_ylabel('Original MUA')
        ax[0, i].spines[['right','top']].set_visible(False)

        # Residual MUA
        ax[1, i].scatter(x, residual, s=35, alpha=0.7)
        ax[1, i].axhline(0, color='black', linestyle='--')
        ax[1, i].set_xlabel('Hand velocity')
        ax[1, i].set_ylabel('Residual MUA')
        ax[1, i].spines[['right','top']].set_visible(False)

    fig.suptitle(f'{area}: Kinematic regression diagnostics')
    fig_dir = f'{utils.PATH}/Figures_revisions/LDA'
    fig_name = f'{subj}_{area}_kinematic_regression_avg.png'
    plt.savefig(os.path.join(fig_dir, fig_name))

    # R2 distribution across channels
    fig, ax = plt.subplots(figsize=(6, 4))

    ax.hist(r2_values, bins=25, edgecolor='black')
    ax.axvline(np.median(r2_values), color='red', linestyle='--',
                label=f'Median R² = {np.median(r2_values):.3f}')
    ax.set_xlabel('Test-set R²')
    ax.set_ylabel('Number of channels')
    ax.set_title(f'{area}: Variance explained by hand velocity')
    ax.legend()
    ax.spines[['right', 'top']].set_visible(False)

    fig_name = f'{subj}_{area}_variance_explained_avg.svg'
    plt.savefig(os.path.join(fig_dir, fig_name))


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

for area in areas:

    ch_inds = mne.pick_channels_regexp(ch_names,f'{area}')
    ch_names_ = np.array(ch_names)[ch_inds]
    mua_data = epochs.copy().pick(ch_names_).get_data()

    plot_kinematic_regression(mua_data, hand_vel,
        lr_train_inds, lr_test_inds, times*1000,
        area, ch_names_, n_channels=2)
