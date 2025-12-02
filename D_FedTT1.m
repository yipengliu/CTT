function [G,fest,comm,time_sum] =  D_FedTT1(client,nd,K,dim,rank,e1,e2,L)
    W=magic(K)'+magic(K);   
    W=W/sum(W(1,:));     
    time_sum=0;  
        start = cputime;
        %%  Computing and Communication
        for k = 1:K
                [t,G]=fedtt(double(client(k).X),e1,size(client(k).X),1,1,rank);  
                client(k).GL=G;
                client(k).tL=t;  
        end
        
        aveU=cell(L,K);  
        for k = 1:K  
            aveU{1,k}=fulltt(client(k).tL,[rank,prod(dim(2:end))]);
        end
 
        for l=2:L
            for m=1:K
                aveU{l,m}=zeros(rank,prod(dim(2:end)));
                for n=1:K
                    aveU{l,m}=aveU{l,m}+W(m,n)*aveU{l-1,n};
                end
            end
        end

        for k=1:K
            aveUL{k}=aveU{L,k};
        end
        for k = 1:K
            client(k).G{1}=client(k).GL{1};
        end
        
		time = cputime-start;
        time_sum=time_sum+time/K;
        %%  error
        fest=0;
        for k=1:K
            Subtract=tensor(double(client(k).X)-full(tt_tensor(double(reshape(client(k).G{1}*aveUL{1},dim)),e2),dim));
            sub=client(k).X.subs;
            fest=fest+norm(Subtract(sub))^2;
%             fest=fest+norm(Subtract)^2;
        end
        %%  Communication cost
        comm=0;
        for l=1:L
            for m=1:K
                comm=comm+nnz(aveU{l,m});
            end
        end
        comm = comm/K;
        
    end 

