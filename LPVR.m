% X Y input and output; order: system order; 
% R Q: prameters for PLS; Alpha: dynamic relation matrix

function [R Q Alpha Omega Tmatrix Beta P obj O] = LPVR(X,Y,order,nfactor)
    %% construct augmentd X
    [nX,mX] = size(X);
    [~,mY] = size(Y);
    Zs = [];
    for i = 1:order
        Xg(:,:,i) = X(i:nX-order+i,:);
        Zs = [Zs Xg(:,:,i)];
    end
    Ys = Y(order:end,:);
    %% calculate prameters
    Zcal = Zs;
    Ycal = Ys;
    Xcal = X;
   
	for k = 1:nfactor
        [J, beta,omega,q] = cpm_beta(Zcal,Ycal,mX,mY,order);
        Beta(:,k) = beta;
        Omega(:,k) = omega;
        Q(:,k) = q;
        Ts = Zcal*(kron(eye(order),Omega(:,k)));
        Us(:,k) = Ycal*Q(:,k);
        % Inner relation
        Alpha(:,k) = inv(Ts'*Ts)*Ts'*Us(:,k);
        Us_hat(:,k) = Ts*Alpha(:,k);
        % deflation
        T = Xcal*Omega(:,k);
        Tmatrix(:,k) = T;
        P(:,k) = Xcal'* T/(T'*T);
        Xcal = Xcal - T*P(:,k)';
        Zcal = Zcal - kron(Ts,P(:,k)');
        O(:,k) = Ycal'*Us_hat(:,k)/(Us_hat(:,k)'*Us_hat(:,k));
%         Ycal = Ycal - Us_hat*O(:,k)'; 
        Ycal = Ycal - Us_hat(:,k)*Q(:,k)'; 
        obj(k) = J;
    end
    R = Omega*inv(P'*Omega);
end
