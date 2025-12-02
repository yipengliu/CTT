function [a] = fulltt(tt, sizes)

%---------------------------

d=tt.d; n=tt.n; ps=tt.ps; core=tt.core; r=tt.r;
% a=core(ps(1):ps(2)-1);
a=core(ps(2):ps(3)-1);
for i=3:d
  cr=core(ps(i):ps(i+1)-1);
  cr=reshape(cr,[r(i),n(i)*r(i+1)]);
  a=reshape(a,[numel(a)/r(i),r(i)]);
%   if(i==2)
%       a=reshape(core(ps(1):ps(2)-1),[numel(core(ps(1):ps(2)-1))/r(2),r(2)])'*a;
%   end
  a=a*cr;
end

if (nargin>1)&&(~isempty(sizes))
    if (numel(sizes)==1)
        sizes = [sizes,1];
    end;
    a = reshape(a, sizes);
end;

return;
