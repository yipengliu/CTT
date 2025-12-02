K=4;
isBinary = 0;  % 1 for logit loss, 0 for square loss
Size=[200,30,30];
Init_R=25;
sp=0.4;
[Xs]=gtensor(K,Size,Init_R,sp);

norm_Xs=0;
for k=1:K
    norm_Xs=norm_Xs+norm(Xs{k})^2;
end
dim=size(Xs{1});
nd = ndims(Xs{1});
for k=1:K
    client(k).X=Xs{k};
end

ranks=5;
e1=0.1;
e2=0.01;
[fest_prev_TT,comm_TT,time_TT]=FedTT1(client,nd,K,dim,ranks,e1,e2);
fprintf('Algorithm: %s, RSE: %.4f, Comm.cost: %.2f, Run Time: %.4fs\n','CTT', fest_prev_TT/norm_Xs, comm_TT, time_TT);

L=3;
[G,fest_prev_DTT,comm_DTT,time_DTT]=D_FedTT1(client,nd,K,dim,ranks,e1,e2,L);    
fprintf('Algorithm: %s, RSE: %.4f, Comm.cost: %.2f, Run Time: %.4fs\n','D_CTT', fest_prev_DTT/norm_Xs, comm_DTT, time_DTT);