%% Calculate parameters by initializing beta, w, and q
function [J, beta, w, q] = cpm_beta(Z,Y,mX,mY,order)
    S = Z'* Y;
    q = rand(mY,1);
    q = q/norm(q);
    beta = rand(order,1);
    beta = beta/norm(beta);
    w = rand(mX,1);
    w = w/norm(w);
%     q = zeros(mY,1);
%     q(1) = 1;
%     beta = zeros(order,1);
%     beta(1) = 1;
%     w = zeros(mX,1);
%     w(1) = 1;
%     w = [0.171358025604405;-0.102967316628470;-0.103935562441666;-0.200214334162497;0.0580550158905469;-0.0608688089364288;0.0607312170420392;0.145968087760727;0.0328793810783952;-0.215356936638725;-0.0655937781942177;0.00581567776440145;0.0458395724468179;-0.0669642201024477;0.0479830011378641;0.0957874277804854;-0.00981312838839523;-0.517012823454721;-0.455498389710072;-0.190643870704141;0.0968717496813955;-0.0783624661281333;-0.0941635051886458;0.00661001605122901;0.162059553307324;-0.00192238450927612;-0.0595516598595602;-0.174352607258306;0.00580242154672476;0.0479661405175169;-0.454308569196939;-0.0460530739023218;0.0222443944463980];
    eps = 1;
    n = 0;
    while eps > 0.0001
        t = Z*kron(eye(order),w);
        u = Y*q;
        
        betanew = inv(t'*t)*t'*u;
        
        G1 = (kron(betanew, eye(mX)))'*Z'*Z*(kron(betanew, eye(mX)));
        b1 = q'*Y'*Z*(kron(betanew, eye(mX)));
        b1 = b1';
        wnew = W_solve_eig(G1, b1);
%         wnew = wnew/norm(wnew);
        
        qnew = Y'*Z*kron(betanew,wnew);
        qnew = qnew/norm(qnew);
        
        eps = max([norm(betanew-beta) norm(wnew-w) norm(qnew-q)]);
        beta = betanew;
        w = wnew;
        q = qnew;
        n = n+1;
    end
    J = w'*(kron(beta,eye(mX))'*S)*q;    
end