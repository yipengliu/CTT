function [fest,comm,time_sum] =  FedTT1(client,nd,K,dim,rank,e1,e2)
    time_sum=0;
    start = cputime;
    %%  Computing and Communication
            for k = 1:K
                [t,G]=fedtt(double(client(k).X),e1,size(client(k).X),1,1,rank);  
                client(k).GL=G;
                client(k).tL=t;
                sumU = zeros(rank,prod(dim(2:end)));
            end
 
            for k = 1:K
                sumU = sumU + fulltt(client(k).tL,[rank,prod(dim(2:end))]);
            end   

            aveU=sumU/K;
 
            for k = 1:K
                client(k).G{1}=client(k).GL{1};
            end

		time = cputime-start;
        time_sum=time_sum+time/K;
        %%  error
        fest=0;
        for k=1:K
           Subtract=tensor(double(client(k).X)-full(tt_tensor(double(reshape(client(k).G{1}*aveU,dim)),e2),dim));
          sub=client(k).X.subs;
           fest=fest+norm(Subtract(sub))^2;
%             fest=fest+norm(Subtract)^2;
        end
        %%  Communication cost
        comm = 0;
        for k = 1:K
                for d = 2:nd
                    comm = comm + numel(client(k).GL{d});
                end
            end
        comm = comm / K;
    end
