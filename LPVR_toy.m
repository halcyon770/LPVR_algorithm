clc
clear

alg_name = 'LPVR';
file_name = 'toy_diag_x20_y10_l5.mat';
load(file_name)
save_flag = 0;

X = X(1:5000,:);
Y = Y(1:5000,:);

%% define hypr-parameters
order = 2;
nfactor = 5;

%% cut training and test samples
X_train = X(1:3000, :);
Y_train = Y(1:3000, :);

X_test = X(3001:5000, :);
Y_test = Y(3001:5000, :);
%% standerdize with training data
m_X = mean(X_train);
v_X = std(X_train);
e_X_train = X_train - m_X;
X_train = e_X_train./v_X;

e_X_test = X_test - m_X;
X_test = e_X_test./v_X;

m_Y = mean(Y_train);
v_Y = std(Y_train);
e_Y_train = Y_train - m_Y;
Y_train = e_Y_train./v_Y;

e_Y_test = Y_test - m_Y;
Y_test = e_Y_test./v_Y;

%% Fit model
[R, Q, Alpha, Omega, Tmatrix, Beta, P, obj] = LPVR(X_train,Y_train,order,nfactor);

%% online prediction
Tmatrix = X_test * R;

[nT, mT] = size(Tmatrix);
[nY, mY] = size(Y_test);

U_hat = zeros(nT-order+1, mT);
Y_hat = zeros(nY-order+1, mY);
for i=1:nfactor
    for j = 1:order
        U_hat(:,i) = U_hat(:,i) + Tmatrix(j:end-order+j,i)*Alpha(j,i)';
    end
    Y_hat = Y_hat + U_hat(:,i) * Q(:,i)';
end

Y_p = Y_test(order:end,:);

%% results
MAE = mean(abs(Y_p-Y_hat))
MSE = mean((Y_p-Y_hat).^2)
MMSE = mean(MSE)

plot([Y_p(:,1),Y_hat(:,1)])
