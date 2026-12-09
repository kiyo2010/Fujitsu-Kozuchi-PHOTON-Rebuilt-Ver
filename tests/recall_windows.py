#!/usr/bin/env python3
"""Isolated PromptRecall regression for upstream b0895da4.
Uses the real C++ retrieval/record-building methods and a mock vocabulary;
not a llama.cpp integration test. Does not modify the checkout.
Run from the repository root. Pass --expect upstream with a pre-fix source
file to reproduce the original behavior.
"""
import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile


def between(text, first, last):
    start = text.index(first)
    return text[start:text.index(last, start)]


def methods(source):
    return (between(source, '    std::vector<llama_token> retrieve_records(int old_end)', '\nprivate:')
            + between(source, '    double record_score(uint32_t terms)', '    const llama_vocab * vocab;'))

HEADER = r"""
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <regex>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
using llama_token=int;
using llama_vocab=std::vector<std::string>;
static bool llama_vocab_is_control(const llama_vocab*, int) {return false;}
static int llama_token_to_piece(const llama_vocab* v,int t,char* out,int n,int,bool) {
    const auto & s=v->at(t); if(s.size()>size_t(n))return -int(s.size());
    std::memcpy(out,s.data(),s.size()); return int(s.size());
}
static unsigned lowest_bit(uint32_t x) {unsigned i=0; while(!(x&1)){++i;x>>=1;}return i;}
struct json {
    std::vector<json> elements; int scalar=0;
    json()=default; json(int v):scalar(v){}
    json(std::initializer_list<json> list):elements(list){}
    static json array(std::initializer_list<json> list={}) {json j;j.elements=list;return j;}
    void push_back(json v){elements.push_back(v);}
    size_t size() const{return elements.size();}
};
class Probe {
    struct UserSpan {enum class Kind {none,inkling,chatml,llama3,gemma,plain};Kind kind;int turn_start,content_start,content_end;};
    struct Record {int start,end;uint32_t terms;double phrase_score;bool excluded,has_reference;};
    const llama_vocab *vocab;
    const std::vector<int> &prompt;
    int limit;
    int record_prompt_end=-1;
    std::array<double,32> record_weights{};
    std::vector<Record> records;
    json restored_ranges;
    int best_start=0;
    UserSpan span()const{return {UserSpan::Kind::plain,0,0,int(prompt.size())};}
    std::vector<int> retrieve_diverse(int) {throw std::runtime_error("unexpected fallback in fixture");}
public:
    Probe(const llama_vocab *v,const std::vector<int>&p,int lim):vocab(v),prompt(p),limit(lim){}
    const auto & ranges()const{return restored_ranges.elements;}
"""

FOOTER = r"""
};
static void run_case(const std::string &name, llama_vocab words,int limit,int expected_old,int expected_new,bool patched,int cutoff=-1,int excluded_end=12) {
    llama_vocab vocab;
    std::unordered_map<std::string,int> intern;
    std::vector<int> tokens;
    for(const auto &w:words) {
        auto [it,added]=intern.emplace(w,int(vocab.size()));
        if(added)vocab.push_back(w);
        tokens.push_back(it->second);
    }
    Probe p(&vocab,tokens,limit);
    auto got=p.retrieve_records(cutoff<0?int(tokens.size()):cutoff);
    std::set<int> distinct;
    std::vector<int> expected;
    int excluded=0;
    bool exclusion=name.find("excluded")!=std::string::npos;
    std::cout<<name<<": ranges=";
    for(auto &r:p.ranges()) {
        int first=r.elements[0].scalar,last=r.elements[1].scalar;
        if(first<0||last>int(tokens.size())||first>=last)throw std::runtime_error("invalid range");
        std::cout<<"["<<first<<","<<last<<") ";
        for(int pos=first;pos<last;++pos) {
            distinct.insert(pos);expected.push_back(tokens[pos]);
            if(exclusion&&pos<excluded_end)++excluded;
        }
    }
    if(patched) {
        int end=-1;
        for(auto &r:p.ranges()) { if(r.elements[0].scalar<end) throw std::runtime_error("overlapping or unordered ranges"); end=r.elements[1].scalar; }
    }
    if(expected!=got||got.size()>size_t(4*limit))throw std::runtime_error("invalid reconstruction or budget");
    int duplicates=int(got.size()-distinct.size());
    std::cout<<"tokens="<<got.size()<<" duplicate_positions="<<duplicates<<" excluded_positions="<<excluded<<"\n";
    int measured=exclusion?excluded:duplicates;
    if(measured!=(patched?expected_new:expected_old))throw std::runtime_error("unexpected result: "+name);
    if((name=="overlap" || name=="overlap_cutoff") && (!distinct.count(1)||!distinct.count(10)))throw std::runtime_error("lost required evidence");
    if(exclusion && name!="short_excluded" && !distinct.count(13))throw std::runtime_error("lost allowed evidence");
    if(name=="short_excluded" && (got.size()!=4||!distinct.count(5)))throw std::runtime_error("lost allowed short record");
    if(name=="short" && (got.size()!=4||!distinct.count(1)))throw std::runtime_error("short-record regression");
    if(name=="nonoverlap" && (got.size()!=8||!distinct.count(1)||!distinct.count(5)))throw std::runtime_error("nonoverlap regression");
}
int main(int argc,char**) {
    bool patched=argc>1;
    run_case("overlap",{"Note:"," alpha"," filler"," filler"," filler"," filler"," filler"," filler"," filler"," filler"," beta","\n",
        "Other:"," filler"," filler"," filler"," filler","\n","alpha"," beta?"},4,4,0,patched);
    run_case("excluded",{"Draft:"," filler"," filler"," filler"," filler"," filler"," filler"," filler"," filler"," filler"," zephyr","\n",
        "Final:"," omega"," filler"," filler"," filler","\n","Ignore"," Draft."," zephyr"," omega?"},4,8,0,patched);
    run_case("jp_excluded",{"【下書き】"," 補足"," 補足"," 補足"," 補足"," 補足"," 補足"," 補足"," 補足"," 補足"," 旧値","\n",
        "【確定】"," 新値"," 補足"," 補足"," 補足","\n","下書き","を除外。"," 旧値"," 新値"},4,8,0,patched);
    run_case("short",{"Note:"," alpha"," filler","\n","Other:"," filler"," filler","\n","alpha?"},4,0,0,patched);
    run_case("short_excluded",{"Draft:"," oldvalue"," filler","\n","Final:"," newvalue"," filler","\n","Ignore"," Draft."," oldvalue"," newvalue?"},4,0,0,patched,-1,4);
    run_case("overlap_cutoff",{"Note:"," alpha"," filler"," filler"," filler"," filler"," filler"," filler"," filler"," filler"," beta","\n",
        "Other:"," filler"," filler"," filler"," filler","\n","alpha"," beta?"},4,4,0,patched,12);
    run_case("nonoverlap",{"Note:"," alpha"," filler","\n","Other:"," beta"," filler","\n","alpha"," beta?"},4,0,0,patched);
}
"""

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, nargs='?', default=Path('src/convert_unlock.cpp'))
    parser.add_argument('--expect', choices=('upstream', 'fixed'), default='fixed')
    parser.add_argument('--cxx', default=shutil.which('g++') or shutil.which('clang++') or 'g++')
    args = parser.parse_args()
    source = methods(args.source.read_text(encoding='utf-8'))
    with tempfile.TemporaryDirectory() as folder:
        cpp = Path(folder) / 'recall.cpp'
        exe = Path(folder) / 'recall.exe'
        cpp.write_text(HEADER + source + FOOTER, encoding='utf-8')
        subprocess.run([args.cxx, '-std=c++17', '-O2', str(cpp), '-o', str(exe)], check=True, timeout=120)
        subprocess.run([str(exe)] + (['fixed'] if args.expect == 'fixed' else []), check=True, timeout=30)
    print('PASS: isolated PromptRecall methods; full native inference not tested.')


if __name__ == '__main__':
    main()
