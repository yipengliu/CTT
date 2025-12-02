function [Xs]=gtensor(K,Size,rank,sp)
% delete Syndata_3.xlsx;
% filename = 'Syndata_3.xlsx';
X=[];
N=length(Size);
size=Size;
size(1)=floor(Size(1)/K);
for n=2:N
    rng(n+10);
    feature{n}=full(sprand(size(n),rank,sp));
end
for k=1:K
    rng(k+100);
    feature{1}=rand(size(1),rank);
    Xs{k}=sptensor(double(ktensor([rand(rank,1)],feature)));
end
end